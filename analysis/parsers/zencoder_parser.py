"""
Parser for Zencoder AI agent trajectory format.

Handles: 20250430_zencoder_ai

Format:
  - Plain text (.txt) with box-drawing character delimiters
  - Messages delimited by: ╭─[N][ROLE]───...╮ ... ╰────...╯
  - ROLE is one of: SYSTEM, HUMAN, AI, TOOL
  - AI blocks may include tool calls: ╭─[N][AI calls ToolName]───...╮
  - Tool names: ZenSearchTool, view, create, edit_text, shell, tool, insert
  - Multiple agent traces per file, separated by '| Zen agent #N traces:'
  - File ends with '| Ensemble agent answer:' section
"""

import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .base import ActionType, BaseParser, Turn


class ZencoderParser(BaseParser):
    """Parser for Zencoder AI agent trajectory logs."""

    format_type = "zencoder"

    COMPATIBLE_MODELS = ["zencoder_ai"]

    # Regex to match the opening line of a message block.
    # Captures: (message_index, role_string)
    # role_string is e.g. "SYSTEM", "HUMAN", "AI", "AI calls ZenSearchTool", "TOOL"
    _BLOCK_HEADER_RE = re.compile(
        r'^╭─\[(\d+)\]\[([^\]]+)\]'
    )
    _BLOCK_CLOSE_RE = re.compile(r'^╰─+╯\s*$')
    _AGENT_SEPARATOR_RE = re.compile(r'^\|\s*Zen agent #(\d+) traces:\s*\|')
    _ENSEMBLE_RE = re.compile(r'^\|\s*Ensemble agent answer:\s*\|')
    _BORDER_RE = re.compile(r'^[│╭╰]')

    # Tool name -> action type mapping for quick classification.
    _TOOL_ACTION_MAP = {
        'ZenSearchTool': ActionType.EXPLORATION,
        'view': ActionType.EXPLORATION,
        'create': ActionType.MODIFICATION,
        'edit_text': ActionType.MODIFICATION,
        'insert': ActionType.MODIFICATION,
        'shell': ActionType.UTILITY,   # sub-classify from command content
        'tool': ActionType.UTILITY,    # diagnostics tool
    }

    def can_parse(self, file_path: Path, data: Any = None) -> bool:
        if file_path.suffix != ".txt":
            return False

        try:
            with open(file_path, "r", encoding="utf-8", errors="replace") as f:
                head = f.read(4000)
        except OSError:
            return False

        # Box-drawing block headers must be present near the start.
        if '╭─[' not in head:
            return False

        # Also check for Zen agent separator or SYSTEM/HUMAN role markers
        # as a quick confirmation (avoids reading deep into the file).
        if 'Zen agent' in head or '[SYSTEM]' in head:
            return True

        return False

    def parse_file(self, file_path: Path) -> Tuple[List[Turn], Dict[str, Any]]:
        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            raw_lines = f.readlines()

        # 1. Extract all message blocks across all agent traces.
        blocks = self._extract_blocks(raw_lines)

        # 2. Extract metadata from initial blocks.
        system_prompt = ""
        prompt = ""
        for block in blocks:
            if block["role"] == "SYSTEM" and not system_prompt:
                system_prompt = block["content"]
            elif block["role"] == "HUMAN" and not prompt:
                prompt = block["content"]
                break

        # 3. Pair AI + TOOL blocks into turns.
        turns = self._build_turns(blocks)

        return turns, {
            "format_type": self.format_type,
            "prompt": prompt,
            "system_prompt": system_prompt,
            "exit_status": "",
            "patch": "",
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _extract_blocks(self, lines: List[str]) -> List[Dict[str, Any]]:
        """Parse all message blocks from the raw lines.

        Returns a list of dicts:
            {
                "index": int,           # message index within its agent
                "role": str,            # SYSTEM | HUMAN | AI | TOOL
                "tool_name": str|None,  # tool name if AI calls X, else None
                "content": str,         # stripped block body
                "agent_num": int,       # which Zen agent (1-based)
            }
        """
        blocks: List[Dict[str, Any]] = []
        current_agent = 1
        in_block = False
        block_info: Dict[str, Any] = {}
        content_lines: List[str] = []

        for raw_line in lines:
            line = raw_line.rstrip('\n\r')

            # Check for agent separator (resets numbering).
            agent_m = self._AGENT_SEPARATOR_RE.search(line)
            if agent_m:
                current_agent = int(agent_m.group(1))
                continue

            # Stop at ensemble section — that's post-processing, not agent traces.
            if self._ENSEMBLE_RE.search(line):
                break

            # Check for block header.
            header_m = self._BLOCK_HEADER_RE.match(line)
            if header_m:
                # Save any previous block that wasn't closed properly.
                if in_block and block_info:
                    block_info["content"] = self._join_content(content_lines)
                    blocks.append(block_info)

                msg_index = int(header_m.group(1))
                role_str = header_m.group(2).strip()

                # Parse role and optional tool name.
                tool_name = None
                if role_str.startswith("AI calls "):
                    tool_name = role_str[len("AI calls "):]
                    role = "AI"
                else:
                    role = role_str  # SYSTEM, HUMAN, AI, TOOL

                block_info = {
                    "index": msg_index,
                    "role": role,
                    "tool_name": tool_name,
                    "agent_num": current_agent,
                }
                content_lines = []
                in_block = True
                continue

            # Check for block close.
            if in_block and self._BLOCK_CLOSE_RE.match(line):
                block_info["content"] = self._join_content(content_lines)
                blocks.append(block_info)
                in_block = False
                block_info = {}
                content_lines = []
                continue

            # Accumulate content lines (strip box-drawing border characters).
            if in_block:
                content_lines.append(self._strip_border(line))

        # Handle unterminated final block.
        if in_block and block_info:
            block_info["content"] = self._join_content(content_lines)
            blocks.append(block_info)

        return blocks

    def _strip_border(self, line: str) -> str:
        """Remove leading/trailing box-drawing border characters from a content line."""
        # Lines inside blocks look like: │ content here │
        # Strip leading '│' and whitespace, trailing '│' and whitespace.
        stripped = line
        if stripped.startswith('│'):
            stripped = stripped[len('│'):]
        stripped = stripped.rstrip()
        if stripped.endswith('│'):
            stripped = stripped[:-len('│')]
        return stripped.rstrip()

    def _join_content(self, lines: List[str]) -> str:
        """Join content lines, stripping leading/trailing blank lines."""
        text = '\n'.join(lines)
        return text.strip()

    def _build_turns(self, blocks: List[Dict[str, Any]]) -> List[Turn]:
        """Build Turn objects from sequential AI + TOOL block pairs."""
        turns: List[Turn] = []
        turn_id = 0
        i = 0
        last_observation = ""

        while i < len(blocks):
            block = blocks[i]

            # Skip SYSTEM and HUMAN blocks — they're context, not agent actions.
            if block["role"] in ("SYSTEM", "HUMAN"):
                i += 1
                continue

            # We expect an AI block (with or without tool call).
            if block["role"] == "AI":
                ai_content = block["content"]
                tool_name = block.get("tool_name")

                # Look for the next TOOL block as the observation.
                observation = ""
                if i + 1 < len(blocks) and blocks[i + 1]["role"] == "TOOL":
                    observation = blocks[i + 1]["content"]
                    i += 2
                else:
                    # AI block with no TOOL response (e.g., final summary).
                    # Skip plain [AI] blocks with no tool call and no TOOL response
                    # — these are pure summaries/thoughts.
                    if tool_name is None:
                        i += 1
                        continue
                    i += 1

                # Build action string from tool_name + arguments.
                action = self._extract_action(ai_content, tool_name)
                thought = self._extract_thought(ai_content)

                # Classify the action.
                action_type = self._classify_action(action, tool_name, ai_content)

                turn = Turn(
                    turn_id=turn_id,
                    input=last_observation,
                    response=ai_content,
                    thought=thought,
                    action=action,
                    observation=observation,
                    action_type=action_type,
                )
                turns.append(turn)
                turn_id += 1
                last_observation = observation
            elif block["role"] == "TOOL":
                # Orphan TOOL block without preceding AI — skip.
                i += 1
            else:
                i += 1

        return turns

    def _extract_thought(self, ai_content: str) -> str:
        """Extract the reasoning portion (before ARGUMENTS:) from AI content."""
        if 'ARGUMENTS:' in ai_content:
            idx = ai_content.index('ARGUMENTS:')
            thought = ai_content[:idx].strip()
        else:
            thought = ai_content.strip()
        return thought

    def _extract_action(self, ai_content: str, tool_name: Optional[str]) -> str:
        """Build a normalized action string from the AI block content.

        For tool calls with ARGUMENTS, extracts the key arguments to form a
        concise action representation similar to other parsers.
        """
        if tool_name is None:
            # Implicit tool call (plain [AI] followed by [TOOL]).
            # Derive action from thought content.
            return self._derive_action_from_thought(ai_content)

        # Parse ARGUMENTS block if present.
        args = self._parse_arguments(ai_content)

        if tool_name == "ZenSearchTool":
            query = args.get("query", args.get("explanation", ""))
            return f"search {query}".strip()

        if tool_name == "view":
            path = args.get("path", "")
            view_range = args.get("view_range", "")
            if view_range:
                return f"view {path} {view_range}".strip()
            return f"view {path}".strip()

        if tool_name == "create":
            path = args.get("path", "")
            return f"create {path}".strip()

        if tool_name == "edit_text":
            path = args.get("path", "")
            return f"edit_file {path}".strip()

        if tool_name == "insert":
            path = args.get("path", "")
            return f"insert {path}".strip()

        if tool_name == "shell":
            command = args.get("command", "")
            return command.strip() if command else "shell"

        if tool_name == "tool":
            # Diagnostics tool — path-based.
            path = args.get("path", "")
            return f"diagnostics {path}".strip()

        # Fallback: tool_name with args summary.
        if args:
            first_val = next(iter(args.values()), "")
            return f"{tool_name} {first_val}".strip()
        return tool_name

    def _parse_arguments(self, content: str) -> Dict[str, str]:
        """Parse the ARGUMENTS: block in an AI message.

        Format:
            ARGUMENTS:

            @key1:
            value1

            @key2:
            value2
        """
        args: Dict[str, str] = {}
        if 'ARGUMENTS:' not in content:
            return args

        args_text = content[content.index('ARGUMENTS:') + len('ARGUMENTS:'):]

        # Split on @key: patterns.
        parts = re.split(r'\n\s*@(\w+):\s*\n', args_text)
        # parts[0] is text before first @key (usually empty)
        # Then alternating: key, value, key, value, ...
        for j in range(1, len(parts) - 1, 2):
            key = parts[j].strip()
            value = parts[j + 1].strip()
            args[key] = value

        return args

    def _derive_action_from_thought(self, ai_content: str) -> str:
        """For implicit tool calls (plain [AI] + [TOOL]), derive an action
        string from the thought content."""
        lower = ai_content.lower()
        if 'version' in lower or 'check current version' in lower:
            return "python --version"
        if 'libraries' in lower or 'packages' in lower or 'pip' in lower:
            return "pip list"
        if 'structure' in lower or 'directory' in lower or 'repo dir' in lower:
            return "find . -type f"
        return ai_content[:100].strip()

    def _classify_action(self, action: str, tool_name: Optional[str],
                         ai_content: str) -> ActionType:
        """Classify the action type.

        Uses tool name for primary classification, then falls back to
        content-based heuristics for shell commands.
        """
        if tool_name is None:
            # Implicit tool call — classify based on derived action.
            if action:
                result = self.classifier.classify(action)
                if result != ActionType.UNKNOWN:
                    return result
            return ActionType.EXPLORATION

        # For shell commands, sub-classify based on the actual command content.
        if tool_name == "shell":
            if action and action != "shell":
                result = self.classifier.classify(action)
                if result != ActionType.UNKNOWN:
                    return result
            return ActionType.UTILITY

        # Use the tool name mapping.
        mapped = self._TOOL_ACTION_MAP.get(tool_name)
        if mapped is not None:
            return mapped

        # Content-based fallback for unknown tools.
        lower_content = ai_content.lower()
        if any(kw in lower_content for kw in ('search', 'find', 'look', 'grep', 'locate')):
            return ActionType.EXPLORATION
        if any(kw in lower_content for kw in ('edit', 'replace', 'modify', 'change', 'fix', 'update', 'create', 'write')):
            return ActionType.MODIFICATION
        if any(kw in lower_content for kw in ('test', 'pytest', 'run test', 'verify')):
            return ActionType.TEST

        return ActionType.UTILITY

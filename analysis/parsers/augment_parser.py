"""
Parser for Augment Agent format trajectories.

Handles: 20250610_augment_agent_v1

Format: .txt files with ANSI color codes (ESC[92m) bracketing tool calls:
  [92m calling tool '<tool_name>' with input:[0m
  param_name
  -------
  param_value
  -------
  ...
  [92m tool '<tool_name>' output(duration: Xm Xs):[0m
  <output>

Interleaved with:
  [92m calling llm[0m
  ... LLM call metadata ...
  [92m llm responded ...[0m
  ... LLM response text ...
  Tool call:
  <tool_name>:<tool_call_id>
"""

import re
from pathlib import Path
from typing import List, Dict, Any, Tuple

from .base import BaseParser, Turn, ActionType


# Regex for ANSI color codes
ANSI_RE = re.compile(r'\x1b\[\d+m|\[(?:\d+)m')


def strip_ansi(text: str) -> str:
    """Remove ANSI escape/color codes from text."""
    return ANSI_RE.sub('', text)


class AugmentParser(BaseParser):
    """Parser for Augment Agent trajectory format."""

    format_type = "augment_agent"

    COMPATIBLE_MODELS = ['augment_agent', 'augment']

    # Pattern matching the tool call header (with ANSI codes)
    # [92m calling tool 'tool_name' with input:[0m
    TOOL_CALL_RE = re.compile(
        r"(?:\x1b\[92m|\[92m)\s*calling tool '([^']+)' with input:\s*(?:\x1b\[0m|\[0m)"
    )

    # Pattern matching tool output header
    # [92m tool 'tool_name' output(duration: 0m 0.3s):[0m
    TOOL_OUTPUT_RE = re.compile(
        r"(?:\x1b\[92m|\[92m)\s*tool '([^']+)' output\(duration:\s*(\d+m\s*[\d.]+s)\):\s*(?:\x1b\[0m|\[0m)"
    )

    # Pattern matching LLM response text
    LLM_RESPONSE_RE = re.compile(
        r"LLM response:\s*\n\s*(.*?)(?=\s*------\s*\n\s*Tool call:|\s*(?:\x1b\[92m|\[92m))",
        re.DOTALL,
    )

    # Pattern matching LLM call header
    LLM_CALL_RE = re.compile(
        r"(?:\x1b\[92m|\[92m)\s*calling llm\s*(?:\x1b\[0m|\[0m)"
    )

    # Pattern matching LLM responded line (contains token counts)
    LLM_RESPONDED_RE = re.compile(
        r"(?:\x1b\[92m|\[92m)\s*llm responded.*?(?:\x1b\[0m|\[0m)"
    )

    def can_parse(self, file_path: Path, data: Any = None) -> bool:
        """Check if file is Augment Agent format."""
        if file_path.suffix != '.txt':
            return False

        try:
            with open(file_path, 'r', encoding='utf-8', errors='replace') as f:
                first_content = f.read(20000)

            # Augment format: has ANSI-wrapped tool calls and LLM call metadata
            has_calling_tool = bool(self.TOOL_CALL_RE.search(first_content))
            has_tool_output = bool(self.TOOL_OUTPUT_RE.search(first_content))
            has_calling_llm = "calling llm" in first_content
            has_llm_responded = "llm responded" in first_content

            return has_calling_tool and (has_tool_output or has_calling_llm or has_llm_responded)
        except Exception:
            return False

    def parse_file(self, file_path: Path) -> Tuple[List[Turn], Dict[str, Any]]:
        """Parse Augment Agent format trajectory file."""
        with open(file_path, 'r', encoding='utf-8', errors='replace') as f:
            content = f.read()

        turns = []
        turn_id = 0
        prompt = ""
        system_prompt = ""
        exit_status = ""

        # The file typically starts with an outer "calling tool 'general_agent'"
        # which wraps the entire session. The first instruction block before
        # the inner LLM calls is the prompt.
        prompt, system_prompt = self._extract_prompts(content)

        # Find all tool call and tool output pairs (inner calls, not outer general_agent)
        tool_calls = list(self.TOOL_CALL_RE.finditer(content))
        tool_outputs = list(self.TOOL_OUTPUT_RE.finditer(content))

        # Find all LLM response blocks for thought extraction
        llm_responses = list(self.LLM_RESPONSE_RE.finditer(content))

        # Build an index of tool output locations for matching
        output_index = {}
        for om in tool_outputs:
            output_index.setdefault(om.group(1), []).append(om)

        # Track which tool outputs have been consumed
        consumed_outputs = set()

        for i, call_match in enumerate(tool_calls):
            tool_name = call_match.group(1)

            # Skip the outer 'general_agent' wrapper call
            if tool_name == 'general_agent':
                continue

            call_pos = call_match.start()

            # Determine end of this call's parameter block:
            # it ends at the next tool output for this tool or the next "calling tool"
            # or the next "calling llm"
            if i + 1 < len(tool_calls):
                next_boundary = tool_calls[i + 1].start()
            else:
                next_boundary = len(content)

            # Find the matching output for this call
            output_match = None
            output_text = ""
            duration = ""
            for om in tool_outputs:
                if id(om) in consumed_outputs:
                    continue
                if om.group(1) == tool_name and om.start() > call_pos:
                    output_match = om
                    consumed_outputs.add(id(om))
                    # Extract output text: from end of output header to next marker
                    output_start = om.end()
                    # Find next marker after this output
                    next_marker = self._find_next_marker(content, output_start)
                    output_text = content[output_start:next_marker].strip()
                    output_text = strip_ansi(output_text)
                    duration = om.group(2)
                    break

            # Extract parameters from the call block
            params_block_start = call_match.end()
            params_block_end = output_match.start() if output_match else next_boundary
            params_text = content[params_block_start:params_block_end]
            params = self._extract_params(params_text)

            # Extract thought: find the LLM response text that precedes this tool call
            thought = self._find_thought_for_call(content, call_pos, llm_responses)

            # Build action string
            action = self._build_action_string(tool_name, params)

            # Classify the action
            action_type = self._classify_tool(tool_name, params, action)

            # Parse execution time from duration string
            exec_time = self._parse_duration(duration)

            # Detect errors in output
            is_error = self._is_error_output(output_text, tool_name)

            turn = Turn(
                turn_id=turn_id,
                thought=thought[:2000] if thought else "",
                action=action,
                observation=output_text[:2000] if output_text else "",
                action_type=action_type,
                execution_time=exec_time,
            )
            turns.append(turn)
            turn_id += 1

        # Determine exit status
        if content:
            clean = strip_ansi(content[-2000:])
            if "tool 'complete' output" in clean or 'Task completed' in clean:
                exit_status = 'submitted'
            elif 'general_agent' in clean and 'output' in clean:
                exit_status = 'submitted'

        return turns, {
            'format_type': self.format_type,
            'exit_status': exit_status,
            'patch': '',
            'prompt': prompt[:2000] if prompt else '',
            'system_prompt': system_prompt[:2000] if system_prompt else '',
        }

    def _extract_prompts(self, content: str) -> Tuple[str, str]:
        """Extract the task prompt and system prompt from the file.

        The Augment format wraps everything in a 'general_agent' call.
        The instruction parameter is the task prompt.
        The system prompt is in the LLM call details.
        """
        prompt = ""
        system_prompt = ""

        # Look for the instruction block after the first 'general_agent' call
        first_call = self.TOOL_CALL_RE.search(content)
        if first_call and first_call.group(1) == 'general_agent':
            # Find instruction parameter
            params_start = first_call.end()
            # The instruction block format:
            #   instruction
            #   -------
            #   <content>
            #   -------
            instr_match = re.search(
                r'instruction\s*\n\s*-{3,}\s*\n(.*?)\n\s*-{3,}',
                content[params_start:params_start + 10000],
                re.DOTALL,
            )
            if instr_match:
                prompt = strip_ansi(instr_match.group(1).strip())

        # Extract system prompt from LLM call details
        sys_match = re.search(
            r'System prompt:\s*\n\s*(.*?)(?=\n\s*------)',
            content[:10000],
            re.DOTALL,
        )
        if sys_match:
            system_prompt = strip_ansi(sys_match.group(1).strip())

        return prompt, system_prompt

    def _extract_params(self, params_text: str) -> Dict[str, str]:
        """Extract parameters from a tool call's parameter block.

        Format:
          param_name
          -------
          param_value
          -------
          param_name2
          -------
          param_value2
          -------
        """
        params = {}
        clean = strip_ansi(params_text)

        # Split by separator lines (3+ dashes)
        parts = re.split(r'\n\s*-{3,}\s*\n', clean)

        # Parts alternate: param_name, param_value, param_name, param_value, ...
        i = 0
        while i + 1 < len(parts):
            key = parts[i].strip()
            value = parts[i + 1].strip()
            # Only accept simple single-word keys (no embedded content)
            if key and re.match(r'^[\w_]+$', key):
                params[key] = value
                i += 2
            else:
                i += 1

        return params

    def _find_thought_for_call(self, content: str, call_pos: int,
                                llm_responses: list) -> str:
        """Find the LLM response text that precedes a tool call."""
        best_response = ""
        best_pos = -1

        for resp_match in llm_responses:
            resp_end = resp_match.end()
            if resp_end <= call_pos and resp_end > best_pos:
                best_pos = resp_end
                best_response = strip_ansi(resp_match.group(1).strip())

        return best_response

    def _find_next_marker(self, content: str, pos: int) -> int:
        """Find the position of the next structural marker after pos."""
        markers = [
            self.TOOL_CALL_RE,
            self.TOOL_OUTPUT_RE,
            self.LLM_CALL_RE,
            self.LLM_RESPONDED_RE,
        ]

        earliest = len(content)
        for marker_re in markers:
            m = marker_re.search(content, pos)
            if m and m.start() < earliest:
                earliest = m.start()

        return earliest

    def _build_action_string(self, tool_name: str, params: Dict[str, str]) -> str:
        """Build a representative action string from tool name and params."""
        if tool_name == 'bash':
            cmd = params.get('command', '')
            if cmd:
                return cmd
            return 'bash'

        if tool_name == 'str_replace_editor':
            command = params.get('command', '')
            path = params.get('path', '')
            if command == 'view':
                view_range = params.get('view_range', '')
                return f"str_replace_editor: view {path} {view_range}".strip()
            elif command == 'str_replace':
                return f"str_replace_editor: str_replace {path}"
            elif command == 'create':
                return f"str_replace_editor: create {path}"
            return f"str_replace_editor: {command} {path}".strip()

        if tool_name == 'sequential_thinking':
            thought = params.get('thought', '')
            return f"sequential_thinking: {thought[:100]}" if thought else 'sequential_thinking'

        if tool_name == 'complete':
            return 'complete'

        return tool_name

    def _classify_tool(self, tool_name: str, params: Dict[str, str],
                       action: str) -> ActionType:
        """Classify a tool call into an action type."""
        # bash: delegate to classifier for the inner command
        if tool_name == 'bash':
            cmd = params.get('command', '')
            if cmd:
                # Strip leading "cd <dir> &&" to classify the real command
                inner = re.sub(r'^cd\s+\S+\s*&&\s*', '', cmd.strip())
                classified = self.classifier.classify(inner)
                if classified != ActionType.UNKNOWN:
                    return classified
                # Fallback: try the full command
                classified = self.classifier.classify(cmd)
                if classified != ActionType.UNKNOWN:
                    return classified
            return ActionType.UTILITY

        # str_replace_editor
        if tool_name == 'str_replace_editor':
            command = params.get('command', '')
            if command == 'view':
                return ActionType.EXPLORATION
            elif command in ('str_replace', 'create', 'insert'):
                return ActionType.MODIFICATION
            return ActionType.MODIFICATION

        # sequential_thinking
        if tool_name in ('sequential_thinking', 'sequentialthinking'):
            return ActionType.UTILITY

        # complete
        if tool_name == 'complete':
            return ActionType.UTILITY

        # Fallback: use general classifier
        return self.classifier.classify(action)

    def _parse_duration(self, duration_str: str) -> float:
        """Parse a duration string like '0m 0.3s' into seconds."""
        if not duration_str:
            return 0.0
        try:
            m = re.match(r'(\d+)m\s*([\d.]+)s', duration_str)
            if m:
                minutes = int(m.group(1))
                seconds = float(m.group(2))
                return minutes * 60.0 + seconds
        except (ValueError, AttributeError):
            pass
        return 0.0

    def _is_error_output(self, output: str, tool_name: str) -> bool:
        """Check if tool output indicates an error."""
        if not output:
            return False
        error_indicators = [
            'Error:', 'error:', 'Traceback (most recent call last)',
            'Exception:', 'FAILED', 'CalledProcessError',
        ]
        return any(indicator in output for indicator in error_indicators)

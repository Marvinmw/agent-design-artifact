"""
Parser for AIME Coder agent format trajectories.

Handles: 20250514_aime_coder

Format: JSON files with content/rationale/tool/parameters/llm_call structure.
"""

import json
import re
from pathlib import Path
from typing import List, Dict, Any, Tuple

from .base import BaseParser, Turn, ActionType


class AIMEParser(BaseParser):
    """Parser for AIME Coder agent trajectory format."""

    format_type = "aime"

    COMPATIBLE_MODELS = ['aime_coder']

    def can_parse(self, file_path: Path, data: Any = None) -> bool:
        """Check if file is AIME format."""
        if file_path.suffix != '.json':
            return False

        if data is None:
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
            except (json.JSONDecodeError, IOError):
                return False

        # Check for AIME structure
        if isinstance(data, dict):
            return 'tool' in data and 'parameters' in data and 'llm_call' in data
        return False

    def parse_file(self, file_path: Path) -> Tuple[List[Turn], Dict[str, Any]]:
        """Parse AIME format trajectory file."""
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        turns = []
        turn_id = 0

        # Extract prompt and system_prompt from the data
        prompt_text = ''
        system_prompt = ''

        # Parse llm_call entries if it's a list or dict
        llm_call = data.get('llm_call', {})

        if isinstance(llm_call, list):
            for entry in llm_call:
                turn = self._parse_llm_entry(entry, turn_id)
                if turn:
                    turns.append(turn)
                    turn_id += 1

        elif isinstance(llm_call, dict):
            prompt = llm_call.get('prompt', '')

            # Prompt can be a list of {Role, Content} dicts or a string
            if isinstance(prompt, list) and prompt:
                # Extract system_prompt and prompt from message list
                for msg in prompt:
                    if isinstance(msg, dict):
                        role = msg.get('Role', msg.get('role', '')).lower()
                        content = msg.get('Content', msg.get('content', ''))
                        if isinstance(content, str):
                            if role == 'system' and not system_prompt:
                                system_prompt = content
                            elif role == 'user' and not prompt_text:
                                prompt_text = content

                parsed_turns = self._parse_prompt_list(prompt, turn_id)
                if parsed_turns:
                    turns.extend(parsed_turns)
                    turn_id += len(parsed_turns)
            elif isinstance(prompt, str) and len(prompt) > 100:
                prompt_text = prompt
                parsed_turns = self._parse_prompt_string(prompt, turn_id)
                if parsed_turns:
                    turns.extend(parsed_turns)
                    turn_id += len(parsed_turns)

            # Check for nested structure
            if not turns:
                for key, value in llm_call.items():
                    if key == 'prompt':
                        continue  # already handled above
                    if isinstance(value, dict):
                        turn = self._parse_llm_entry(value, turn_id)
                        if turn:
                            turns.append(turn)
                            turn_id += 1
                    elif isinstance(value, list):
                        for entry in value:
                            turn = self._parse_llm_entry(entry, turn_id)
                            if turn:
                                turns.append(turn)
                                turn_id += 1

        # Also create a turn from the main tool/parameters
        main_tool = data.get('tool', '')
        main_params = data.get('parameters', {})
        main_rationale = data.get('rationale', '')

        if main_tool:
            action = self._format_tool_action(main_tool, main_params)
            turn = Turn(
                turn_id=turn_id,
                response=main_rationale if main_rationale else '',
                thought=main_rationale if main_rationale else '',
                action=action,
                observation='',
            )
            turn.action_type = self.classifier.classify(action)
            turns.insert(0, turn)  # Insert at beginning as main action

        return turns, {
            'format_type': self.format_type,
            'exit_status': '',
            'patch': '',
            'prompt': prompt_text,
            'system_prompt': system_prompt,
        }

    def _parse_prompt_list(self, messages: list, start_turn_id: int) -> List[Turn]:
        """Parse conversation history from list of {Role, Content} dicts.

        Assistant messages contain <rationale>...</rationale> and
        <tool name="...">...</tool> XML blocks.
        User messages after assistant actions contain tool output (observations).
        """
        turns = []
        turn_id = start_turn_id
        current_thought = ""
        current_action = ""
        current_input = ""
        current_response = ""

        for msg in messages:
            if not isinstance(msg, dict):
                continue
            role = msg.get('Role', msg.get('role', '')).lower()
            content = msg.get('Content', msg.get('content', ''))
            if not isinstance(content, str):
                continue

            if role == 'assistant':
                current_response = content
                # Extract rationale as thought
                rationale_match = re.search(r'<rationale>(.*?)</rationale>', content, re.DOTALL)
                if rationale_match:
                    current_thought = rationale_match.group(1).strip()

                # Extract tool call: <tool name="bash"><command>...</command></tool>
                tool_match = re.search(r'<tool\s+name="(\w+)"[^>]*>(.*?)</tool>', content, re.DOTALL)
                if tool_match:
                    tool_name = tool_match.group(1)
                    tool_body = tool_match.group(2).strip()
                    current_action = self._format_xml_tool(tool_name, tool_body)
                else:
                    # Try <tool_call> format
                    tc_match = re.search(r'<tool_call>\s*(\w+)\s*\((.*?)\)\s*</tool_call>', content, re.DOTALL)
                    if tc_match:
                        current_action = f"{tc_match.group(1)}({tc_match.group(2).strip()})"

            elif role == 'user':
                # Track input for next assistant turn
                if current_action:
                    # Skip the initial task prompt (first user message)
                    if content.startswith('[Task]') or content.startswith('<uploaded_files>'):
                        current_input = content
                        continue
                    turn = Turn(
                        turn_id=turn_id,
                        input=current_input,
                        response=current_response,
                        thought=current_thought,
                        action=current_action,
                        observation=content,
                    )
                    turn.action_type = self.classifier.classify(current_action)
                    turns.append(turn)
                    turn_id += 1
                    current_thought = ""
                    current_action = ""
                    current_response = ""
                # Current user message becomes input for next turn
                current_input = content

        # Flush pending
        if current_action:
            turn = Turn(
                turn_id=turn_id,
                input=current_input,
                response=current_response,
                thought=current_thought,
                action=current_action,
                observation='',
            )
            turn.action_type = self.classifier.classify(current_action)
            turns.append(turn)

        return turns

    def _format_xml_tool(self, tool_name: str, tool_body: str) -> str:
        """Format XML tool call into classifiable action string."""
        if tool_name == 'bash':
            cmd_match = re.search(r'<command>(.*?)</command>', tool_body, re.DOTALL)
            if cmd_match:
                return cmd_match.group(1).strip()
            return tool_body
        if tool_name == 'str_replace_editor':
            cmd_match = re.search(r'<command>(\w+)</command>', tool_body)
            path_match = re.search(r'<path>(.*?)</path>', tool_body, re.DOTALL)
            cmd = cmd_match.group(1) if cmd_match else 'view'
            path = path_match.group(1).strip() if path_match else ''
            if cmd == 'view':
                return f"cat {path}" if path else 'cat'
            return f"{cmd} {path}".strip()
        if tool_name in ('codebase_search', 'grep_search', 'search'):
            query_match = re.search(r'<query>(.*?)</query>', tool_body, re.DOTALL)
            query = query_match.group(1).strip() if query_match else tool_body
            return f"grep -r '{query}'"
        if tool_name == 'sequential_thinking':
            return 'sequential_thinking:'
        return f"{tool_name}: {tool_body}"

    def _parse_prompt_string(self, prompt: str, start_turn_id: int) -> List[Turn]:
        """Parse a conversation history string from llm_call.prompt.

        The prompt contains messages in formats like:
        Role: assistant
        Content: <rationale>thinking...</rationale>
        <tool_call>grep_search(query="...", path="...")</tool_call>

        Role: tool
        Content: [tool output]
        """
        turns = []
        turn_id = start_turn_id

        # Split by Role: markers
        role_pattern = r'Role:\s*(assistant|user|tool|system)\s*\n\s*Content:\s*'
        parts = re.split(role_pattern, prompt, flags=re.IGNORECASE)

        # parts: [preamble, role1, content1, role2, content2, ...]
        current_thought = ""
        current_action = ""
        current_input = ""
        current_response = ""

        i = 1  # skip preamble
        while i < len(parts) - 1:
            role = parts[i].strip().lower()
            content = parts[i + 1].strip() if i + 1 < len(parts) else ""
            i += 2

            if role == 'assistant':
                current_response = content
                # Extract rationale as thought
                rationale_match = re.search(r'<rationale>(.*?)</rationale>', content, re.DOTALL)
                if rationale_match:
                    current_thought = rationale_match.group(1).strip()

                # Extract tool calls as actions
                tool_call_match = re.search(
                    r'<tool_call>\s*(\w+)\s*\((.*?)\)\s*</tool_call>',
                    content, re.DOTALL
                )
                if tool_call_match:
                    tool_name = tool_call_match.group(1)
                    tool_args = tool_call_match.group(2).strip()
                    current_action = f"{tool_name}({tool_args})"
                else:
                    # Check for other action patterns: function calls without XML
                    func_match = re.search(
                        r'(?:grep_search|view_file|execute_command|str_replace|'
                        r'edit_file|search_dir|find_file|create_file)\s*\(.*?\)',
                        content, re.DOTALL
                    )
                    if func_match:
                        current_action = func_match.group(0)

                # If no thought from rationale, use content before tool call
                if not current_thought and content:
                    # Strip out tool calls to get thought text
                    thought_text = re.sub(r'<rationale>.*?</rationale>', '', content, flags=re.DOTALL)
                    thought_text = re.sub(r'<tool_call>.*?</tool_call>', '', thought_text, flags=re.DOTALL)
                    thought_text = thought_text.strip()
                    if thought_text:
                        current_thought = thought_text

            elif role == 'user':
                current_input = content

            elif role == 'tool':
                # Tool response is the observation
                if current_action:
                    turn = Turn(
                        turn_id=turn_id,
                        input=current_input,
                        response=current_response,
                        thought=current_thought,
                        action=current_action,
                        observation=content,
                    )
                    turn.action_type = self.classifier.classify(current_action)
                    turns.append(turn)
                    turn_id += 1
                    current_thought = ""
                    current_action = ""
                    current_response = ""

        # Flush remaining action without observation
        if current_action:
            turn = Turn(
                turn_id=turn_id,
                input=current_input,
                response=current_response,
                thought=current_thought,
                action=current_action,
                observation='',
            )
            turn.action_type = self.classifier.classify(current_action)
            turns.append(turn)

        return turns

    def _parse_llm_entry(self, entry: Any, turn_id: int) -> Turn:
        """Parse an LLM call entry."""
        if not isinstance(entry, dict):
            return None

        tool = entry.get('tool', entry.get('function', ''))
        params = entry.get('parameters', entry.get('arguments', entry.get('args', {})))
        thought = entry.get('rationale', entry.get('thought', entry.get('reasoning', '')))
        observation = entry.get('output', entry.get('result', entry.get('observation', '')))

        if not tool:
            return None

        action = self._format_tool_action(tool, params)

        # Use the raw entry as the response content
        raw_response = json.dumps(entry) if entry else ''

        turn = Turn(
            turn_id=turn_id,
            response=raw_response,
            thought=thought if thought else '',
            action=action,
            observation=str(observation) if observation else '',
        )
        turn.action_type = self.classifier.classify(action)
        return turn

    def _format_tool_action(self, tool: str, params: Any) -> str:
        """Format tool and parameters into action string."""
        if not params:
            return tool

        if isinstance(params, dict):
            if 'command' in params:
                return params['command']
            elif 'path' in params:
                return f"{tool} {params['path']}"
            elif 'file_path' in params:
                return f"{tool} {params['file_path']}"
            else:
                # Format as tool with key params
                param_str = ', '.join(f"{k}={v}" for k, v in list(params.items())[:3])
                return f"{tool}({param_str})"

        return f"{tool} {str(params)}"

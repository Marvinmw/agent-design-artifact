"""
Parser for EPAM AI Run format trajectories.

Handles: 20241212_epam-ai-run-claude-3-5-sonnet, 20250228_epam-ai-run-*, 20250804_epam-ai-run-*

Format: .traj files with {llm_call_data: [{role, content}], final_result: {...}}
Content blocks may contain tool_use/tool_result patterns.
"""

import json
from pathlib import Path
from typing import List, Dict, Any, Tuple

from .base import BaseParser, Turn, ActionType


class EPAMParser(BaseParser):
    """Parser for EPAM AI Run trajectory format."""

    format_type = "epam"

    COMPATIBLE_MODELS = ['epam-ai-run']

    def can_parse(self, file_path: Path, data: Any = None) -> bool:
        """Check if file is EPAM format."""
        if file_path.suffix != '.traj':
            return False

        if data is None:
            try:
                with open(file_path, encoding='utf-8', errors='replace') as f:
                    data = json.load(f)
            except (json.JSONDecodeError, IOError):
                return False

        # EPAM format 1: dict with llm_call_data key
        if isinstance(data, dict) and 'llm_call_data' in data:
            return True

        # EPAM format 2 (2025+): list with single dict containing multiple UUID-keyed entries
        if isinstance(data, list) and len(data) == 1:
            first = data[0]
            if isinstance(first, dict) and len(first) > 0:
                # Check first UUID key's value for author_name/message
                first_key = list(first.keys())[0]
                entry = first[first_key]
                if isinstance(entry, dict) and 'author_name' in entry and 'message' in entry:
                    return True

        return False

    def parse_file(self, file_path: Path) -> Tuple[List[Turn], Dict[str, Any]]:
        """Parse EPAM format trajectory file."""
        with open(file_path, encoding='utf-8', errors='replace') as f:
            data = json.load(f)

        # Check format type
        if isinstance(data, list):
            return self._parse_format_v2(data)

        turns = []
        llm_calls = data.get('llm_call_data', [])

        # Extract prompt and system_prompt from message list
        prompt_text = ''
        system_prompt = ''
        for msg in llm_calls:
            role = msg.get('role', '')
            content = msg.get('content', '')
            if role == 'system' and not system_prompt:
                if isinstance(content, str):
                    system_prompt = content
                elif isinstance(content, list):
                    system_prompt = ' '.join(
                        b.get('text', '') for b in content
                        if isinstance(b, dict) and b.get('type') == 'text'
                    )
            elif role == 'user' and not prompt_text:
                if isinstance(content, str):
                    prompt_text = content
                elif isinstance(content, list):
                    prompt_text = ' '.join(
                        b.get('text', '') for b in content
                        if isinstance(b, dict) and b.get('type') == 'text'
                    )

        turn_id = 0
        current_thought = ""
        current_action = ""
        current_input = ""
        current_response = ""

        for msg in llm_calls:
            role = msg.get('role', '')
            content = msg.get('content', '')

            # Handle content as list of content blocks
            if isinstance(content, list):
                if role == 'assistant':
                    # Build full response text from all text blocks
                    current_response = ' '.join(
                        b.get('text', '') for b in content
                        if isinstance(b, dict) and b.get('type') == 'text'
                    )

                for block in content:
                    if isinstance(block, dict):
                        block_type = block.get('type', '')

                        if block_type == 'text':
                            text = block.get('text', '')
                            if role == 'assistant':
                                thought, action = self._extract_thought_action(text)
                                if thought:
                                    current_thought = thought
                                if action:
                                    current_action = action
                                elif not action and text and not current_action:
                                    current_thought = text

                        elif block_type == 'tool_use':
                            tool_name = block.get('name', '')
                            tool_input = block.get('input', {})

                            if tool_name == 'str_replace_editor':
                                command = tool_input.get('command', '')
                                path = tool_input.get('path', '')
                                current_action = f"{command} {path}" if path else command
                            elif tool_name == 'bash':
                                current_action = tool_input.get('command', str(tool_input))
                            else:
                                current_action = f"{tool_name}: {str(tool_input)}"

                        elif block_type == 'tool_result':
                            observation = block.get('content', str(block))
                            if current_action:
                                turn = Turn(
                                    turn_id=turn_id,
                                    input=current_input,
                                    response=current_response,
                                    thought=current_thought,
                                    action=current_action,
                                    observation=str(observation),
                                )
                                turn.action_type = self.classifier.classify(current_action)
                                turns.append(turn)
                                turn_id += 1
                                current_thought = ""
                                current_action = ""
                                current_response = ""

                if role == 'user':
                    current_input = ' '.join(
                        b.get('text', '') for b in content
                        if isinstance(b, dict) and b.get('type') == 'text'
                    )

            elif isinstance(content, str):
                if role == 'assistant':
                    current_response = content
                    thought, action = self._extract_thought_action(content)
                    if thought:
                        current_thought = thought
                    if action:
                        current_action = action
                elif role == 'user':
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
                    current_input = content

        # Flush pending final turn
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

        final_result = data.get('final_result', {})
        return turns, {
            'format_type': self.format_type,
            'exit_status': final_result.get('exit_status', ''),
            'patch': final_result.get('submission', final_result.get('patch', '')),
            'prompt': prompt_text,
            'system_prompt': system_prompt,
        }

    def _parse_format_v2(self, data: List) -> Tuple[List[Turn], Dict[str, Any]]:
        """Parse EPAM format v2 (2025+): list with single dict containing UUID-keyed entries."""
        turns = []
        turn_id = 0
        current_thought = ""
        current_action = ""
        current_response = ""

        # data is [{ uuid1: {...}, uuid2: {...}, ... }]
        if not data or not isinstance(data[0], dict):
            return turns, {'format_type': self.format_type, 'exit_status': '', 'patch': '',
                           'prompt': '', 'system_prompt': ''}

        entries_dict = data[0]

        # Extract prompt from first 'Thoughts' entry (it typically contains the task)
        prompt_text = ''
        system_prompt = ''
        for uuid_key, content in entries_dict.items():
            if isinstance(content, dict):
                author = content.get('author_name', '').lower()
                message = content.get('message', '')
                if author == 'thoughts' and not prompt_text and message:
                    prompt_text = message
                    break

        for uuid_key, content in entries_dict.items():
            if not isinstance(content, dict):
                continue

            author = content.get('author_name', '')
            message = content.get('message', '')
            author_lower = author.lower()

            if author_lower == 'thoughts':
                current_thought = message
                current_response = message
                # Extract action from thought text
                thought, action = self._extract_thought_action(message)
                if action:
                    current_action = action
                elif message:
                    # Look for action keywords in the thought
                    lower_msg = message.lower()
                    if 'let me' in lower_msg or 'i will' in lower_msg or "let's" in lower_msg:
                        # The next tool call will be the action
                        pass
            elif author_lower in ('str replace editor', 'bash', 'execute bash'):
                # This is a tool response (observation)
                # If we have a thought, this completes a turn
                if current_thought:
                    # Infer action from observation type
                    if not current_action:
                        if 'Here\'s the files and directories' in message:
                            current_action = 'list directory'
                        elif 'running `cat -n`' in message:
                            current_action = 'view file'
                        elif 'File created successfully' in message:
                            current_action = 'create file'
                        elif 'applied successfully' in message.lower() or 'has been edited' in message.lower():
                            current_action = 'edit file'
                        else:
                            current_action = f'{author.lower()}'

                    turn = Turn(
                        turn_id=turn_id,
                        response=current_response,
                        thought=current_thought,
                        action=current_action,
                        observation=message if message else '',
                    )
                    turn.action_type = self.classifier.classify(current_action)
                    turns.append(turn)
                    turn_id += 1
                    current_thought = ""
                    current_action = ""
                    current_response = ""

        # Flush pending final turn
        if current_action:
            turn = Turn(
                turn_id=turn_id,
                response=current_response,
                thought=current_thought,
                action=current_action,
                observation='',
            )
            turn.action_type = self.classifier.classify(current_action)
            turns.append(turn)

        return turns, {
            'format_type': self.format_type,
            'exit_status': '',
            'patch': '',
            'prompt': prompt_text,
            'system_prompt': system_prompt,
        }

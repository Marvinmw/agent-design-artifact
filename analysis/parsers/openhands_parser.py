"""
Parser for OpenHands format trajectories.

Handles: 20241029_OpenHands-*, 20250203_openhands_*, 20250415_openhands,
         20250520_openhands_*, 20250524_openhands_*, 20250807_openhands_*, 20250716_openhands_*

Format: [{role, content, tool_calls?}] - chat array with tool_calls in assistant messages
"""

import json
from pathlib import Path
from typing import List, Dict, Any, Tuple

from .base import BaseParser, Turn, ActionType


class OpenHandsParser(BaseParser):
    """Parser for OpenHands trajectory format."""

    format_type = "openhands"

    # Models that use this format
    COMPATIBLE_MODELS = [
        'OpenHands', 'openhands',
    ]

    def can_parse(self, file_path: Path, data: Any = None) -> bool:
        """Check if file is OpenHands format."""
        if file_path.suffix != '.json':
            return False

        if data is None:
            try:
                with open(file_path, encoding='utf-8', errors='replace') as f:
                    data = json.load(f)
            except (json.JSONDecodeError, IOError):
                return False

        # OpenHands is a list with tool_calls in assistant messages
        if not isinstance(data, list) or len(data) < 2:
            return False

        # Check if any assistant message has tool_calls
        for msg in data:
            if isinstance(msg, dict) and msg.get('role') == 'assistant':
                if 'tool_calls' in msg:
                    return True

        return False

    def parse_file(self, file_path: Path) -> Tuple[List[Turn], Dict[str, Any]]:
        """Parse OpenHands format trajectory file."""
        with open(file_path, encoding='utf-8', errors='replace') as f:
            data = json.load(f)

        turns = []
        turn_id = 0
        current_thought = ""
        current_response = ""  # Full raw assistant message content
        # pending_actions: list of actions from multi-tool_call assistant messages
        pending_actions = []
        last_observation = ""  # Tracks the previous observation (input for next turn)

        # Extract system_prompt and prompt from the conversation
        system_prompt = ""
        prompt = ""
        for msg in data:
            role = msg.get('role', '')
            if role == 'system' and not system_prompt:
                system_prompt = self._normalize_content(msg.get('content', ''))
            elif role == 'user' and not prompt:
                prompt = self._normalize_content(msg.get('content', ''))
            if system_prompt and prompt:
                break

        for msg in data:
            role = msg.get('role', '')
            content = self._normalize_content(msg.get('content', ''))
            tool_calls = msg.get('tool_calls', [])

            if role == 'assistant':
                # Capture the full raw assistant message as response
                current_response = content

                # Extract thought from content
                thought, action = self._extract_thought_action(content)
                current_thought = thought if thought else content

                # Extract action(s) from tool_calls if available
                pending_actions = []
                if tool_calls:
                    for tc in tool_calls:
                        if isinstance(tc, dict):
                            func = tc.get('function', {})
                            func_name = func.get('name', '')
                            args_str = func.get('arguments', '{}')

                            # Parse arguments
                            try:
                                args = json.loads(args_str) if isinstance(args_str, str) else args_str
                            except json.JSONDecodeError:
                                args = {'raw': args_str}

                            # Extract command based on function name
                            extracted = ''
                            if func_name == 'execute_bash':
                                extracted = args.get('command', '')
                            elif func_name == 'str_replace_editor':
                                cmd = args.get('command', '')
                                path = args.get('path', '')
                                extracted = f"{cmd} {path}" if path else cmd
                            elif func_name in ('write_file', 'create_file'):
                                extracted = f"create {args.get('path', '')}"
                            elif func_name in ('read_file', 'view_file'):
                                extracted = f"cat {args.get('path', '')}"
                            # Refact_Agent tool names
                            elif func_name == 'cat':
                                paths = args.get('paths', [])
                                extracted = f"cat {' '.join(paths)}" if paths else 'cat'
                            elif func_name == 'tree':
                                path = args.get('path', args.get('root', '/'))
                                extracted = f"tree {path}"
                            elif func_name in ('search_pattern', 'search', 'grep_search'):
                                pattern = args.get('pattern', args.get('query', ''))
                                extracted = f"grep {pattern}" if pattern else f"{func_name}"
                            elif func_name in ('patch', 'diff_apply'):
                                extracted = f"patch {str(args)}"
                            elif func_name == 'submit':
                                extracted = 'submit'
                            elif func_name == 'think':
                                # Think is reasoning, not an action - skip
                                continue
                            else:
                                extracted = f"{func_name}: {str(args)}"

                            if extracted:
                                pending_actions.append(extracted)
                elif action:
                    # Fall back to action extracted from content (XML-style tags)
                    pending_actions = [action]

            elif role == 'tool' and pending_actions:
                # Tool role is the observation -- pair with next pending action
                current_action = pending_actions.pop(0)
                observation = content
                if observation.startswith('OBSERVATION:'):
                    observation = observation[12:].strip()

                turn = Turn(
                    turn_id=turn_id,
                    input=last_observation,
                    response=current_response,
                    thought=current_thought,
                    action=current_action,
                    observation=observation,
                )
                turn.action_type = self.classifier.classify(current_action)
                turns.append(turn)
                turn_id += 1
                last_observation = observation
                current_thought = ""
                current_response = ""

            elif role == 'user' and pending_actions:
                # User message can also be observation (when no tool role)
                # Skip if it's an instruction/prompt
                if not content.startswith(('Here\'s a running example', 'You are OpenHands', '<ROLE>')):
                    current_action = pending_actions.pop(0)
                    observation = content
                    if observation.startswith('OBSERVATION:'):
                        observation = observation[12:].strip()

                    turn = Turn(
                        turn_id=turn_id,
                        input=last_observation,
                        response=current_response,
                        thought=current_thought,
                        action=current_action,
                        observation=observation,
                    )
                    turn.action_type = self.classifier.classify(current_action)
                    turns.append(turn)
                    turn_id += 1
                    last_observation = observation
                    current_thought = ""
                    current_response = ""

            elif role == 'user' and not pending_actions:
                # Track user message as potential input for the next turn
                last_observation = content

        # Flush pending final turn(s) (trajectory ended with assistant message)
        for current_action in pending_actions:
            turn = Turn(
                turn_id=turn_id,
                input=last_observation,
                response=current_response,
                thought=current_thought,
                action=current_action,
                observation='',
            )
            turn.action_type = self.classifier.classify(current_action)
            turns.append(turn)
            turn_id += 1

        return turns, {
            'format_type': self.format_type,
            'exit_status': '',
            'patch': '',
            'prompt': prompt,
            'system_prompt': system_prompt,
        }

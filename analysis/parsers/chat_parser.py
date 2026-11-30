"""
Parser for simple chat format trajectories.

Handles: bloop, enginelabs, codeshellagent, entroPO, Refact_Agent, honeycomb, trae, marscode, etc.

Format: [{role, content}] - chat array where actions are in bash code blocks or XML function tags
"""

import json
import re
from pathlib import Path
from typing import List, Dict, Any, Tuple

from .base import BaseParser, Turn, ActionType


class ChatParser(BaseParser):
    """Parser for simple chat trajectory format."""

    format_type = "chat"

    # Models that use this format
    COMPATIBLE_MODELS = [
        'bloop', 'enginelabs', 'codeshellagent', 'entroPO',
        'Refact_Agent', 'honeycomb', 'trae', 'marscode',
        'SAGE_OpenHands', 'sonar-foundation-agent',
    ]

    def can_parse(self, file_path: Path, data: Any = None) -> bool:
        """Check if file is simple chat format."""
        if file_path.suffix != '.json':
            return False

        if data is None:
            try:
                with open(file_path, encoding='utf-8', errors='replace') as f:
                    data = json.load(f)
            except (json.JSONDecodeError, IOError):
                return False

        # Simple chat is a list with role and content
        if not isinstance(data, list) or len(data) < 2:
            return False

        first_item = data[0]
        if not isinstance(first_item, dict):
            return False

        # Check for role and content keys (no tool_calls - that's OpenHands)
        has_role_content = 'role' in first_item and 'content' in first_item

        # Exclude OpenHands (has tool_calls)
        for msg in data:
            if isinstance(msg, dict) and 'tool_calls' in msg:
                return False

        return has_role_content

    def parse_file(self, file_path: Path) -> Tuple[List[Turn], Dict[str, Any]]:
        """Parse simple chat format trajectory file."""
        with open(file_path, encoding='utf-8', errors='replace') as f:
            data = json.load(f)

        turns = []
        turn_id = 0
        current_thought = ""
        current_action = ""
        current_response = ""  # Full raw assistant message content
        last_observation = ""  # Tracks previous observation (input for next turn)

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
        # If no system message found, still try to get prompt
        if not prompt:
            for msg in data:
                if msg.get('role') == 'user':
                    prompt = self._normalize_content(msg.get('content', ''))
                    break

        for i, msg in enumerate(data):
            role = msg.get('role', '')
            content = self._normalize_content(msg.get('content', ''))
            agent = msg.get('agent', '')  # For Trae/Marscode format

            if role == 'assistant':
                # Capture the full raw assistant message as response
                current_response = content

                # Try multiple extraction methods
                thought, action = self._extract_action_from_content(content)
                current_thought = thought if thought else content
                # Clean trailing markers from thought (e.g., Marscode "### Action:")
                current_thought = re.sub(r'\s*###\s*Action:\s*$', '', current_thought).strip()
                if action:
                    current_action = action
                else:
                    # Clear stale action to prevent pairing with wrong observation
                    current_action = ""

            elif role == 'tool' and current_action:
                # Tool role is observation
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
                current_action = ""
                current_response = ""

            elif role == 'user' and current_action:
                # User message after assistant might be observation
                # Skip system prompts and initial task descriptions
                skip_patterns = [
                    '<uploaded_files>', '<pr_description>', '<instructions>',
                    '"prompt":', 'TASK', 'You are',
                ]
                if not any(content.startswith(p) for p in skip_patterns):
                    turn = Turn(
                        turn_id=turn_id,
                        input=last_observation,
                        response=current_response,
                        thought=current_thought,
                        action=current_action,
                        observation=content,
                    )
                    turn.action_type = self.classifier.classify(current_action)
                    turns.append(turn)
                    turn_id += 1
                    last_observation = content
                    current_thought = ""
                    current_action = ""
                    current_response = ""

            elif role == 'user' and not current_action:
                # Check if this user message contains Honeycomb JSON commands
                # that are actually actions (honeycomb sends actions as user messages)
                honeycomb_action = self._try_honeycomb_action(content)
                if honeycomb_action:
                    current_action = honeycomb_action
                    current_thought = ""
                    current_response = ""
                else:
                    # Track user message as potential input for the next turn
                    last_observation = content

        # Flush pending final turn
        if current_action:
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

        return turns, {
            'format_type': self.format_type,
            'exit_status': '',
            'patch': '',
            'prompt': prompt,
            'system_prompt': system_prompt,
        }

    def _extract_action_from_content(self, content: str) -> Tuple[str, str]:
        """Extract thought and action from assistant content, handling multiple formats."""
        thought = ""
        action = ""

        # 1. Try XML function-call format: <function=execute_bash><parameter=cmd>CMD</parameter></function>
        func_match = re.search(r'<function=(\w+)>(.*?)(?:</function>|$)', content, re.DOTALL)
        if func_match:
            func_name = func_match.group(1)
            func_body = func_match.group(2)

            # Get thought from text before the function call
            pre_func = content[:func_match.start()].strip()
            if pre_func:
                thought = pre_func

            if func_name == 'execute_bash':
                cmd_match = re.search(r'<parameter=(?:cmd|command)>(.*?)(?:</parameter>|$)', func_body, re.DOTALL)
                if cmd_match:
                    action = cmd_match.group(1).strip()
                else:
                    action = func_body.strip()
            elif func_name == 'file_editor' or func_name == 'str_replace_editor':
                cmd_match = re.search(r'<parameter=command>(\w+)</parameter>', func_body)
                path_match = re.search(r'<parameter=path>(.*?)</parameter>', func_body, re.DOTALL)
                if cmd_match:
                    cmd = cmd_match.group(1)
                    path = path_match.group(1).strip() if path_match else ''
                    action = f"{cmd} {path}".strip()
                else:
                    action = f"{func_name}: {func_body}"
            elif func_name == 'search':
                action = f"search {func_body}"
            else:
                action = f"{func_name}: {func_body}"

            return thought, action

        # 2a. Try <execute_bash>CMD</execute_bash> tags (CodeShellAgent format)
        exec_tag_match = re.search(r'<execute_bash>\s*(.*?)\s*</execute_bash>', content, re.DOTALL)
        if exec_tag_match:
            action = exec_tag_match.group(1).strip()
            pre = content[:exec_tag_match.start()].strip()
            if pre:
                thought = pre
            return thought, action

        # 2b. Try <execute_ipython>CODE</execute_ipython> tags (CodeShellAgent format)
        ipy_match = re.search(r'<execute_ipython>\s*(.*?)\s*</execute_ipython>', content, re.DOTALL)
        if ipy_match:
            action = ipy_match.group(1).strip()
            pre = content[:ipy_match.start()].strip()
            if pre:
                thought = pre
            return thought, action

        # 2c. Try execute_bash with newline-separated parameter format
        # execute_bash: \n  <parameter=cmd>CMD</parameter>
        exec_match = re.search(r'execute_bash.*?<parameter=(?:cmd|command)>(.*?)(?:</parameter>|$)', content, re.DOTALL)
        if exec_match:
            action = exec_match.group(1).strip()
            pre = content[:exec_match.start()].strip()
            if pre:
                thought = pre
            return thought, action

        # 3. Try Honeycomb JSON command in assistant message
        json_match = re.search(r'\{[^{}]*"command"\s*:\s*"([^"]+)"[^{}]*\}', content)
        if json_match:
            action = json_match.group(1)
            pre = content[:json_match.start()].strip()
            if pre:
                thought = pre
            return thought, action

        # 4. Fall back to base class extraction (code blocks, Running command:, etc.)
        return self._extract_thought_action(content)

    def _try_honeycomb_action(self, content: str) -> str:
        """Try to extract Honeycomb JSON action from user message content."""
        # Honeycomb sends actions as JSON in user messages
        # Pattern: {"prompt": "COMMAND", "command": "CREATE-FILE", ...}
        try:
            # Content might be a JSON string (possibly double-encoded)
            decoded = content
            if decoded.startswith('"') and decoded.endswith('"'):
                decoded = json.loads(decoded)

            if isinstance(decoded, str) and decoded.strip().startswith('{'):
                obj = json.loads(decoded)
                if isinstance(obj, dict) and 'command' in obj:
                    return obj['command']
        except (json.JSONDecodeError, TypeError):
            pass
        return ""

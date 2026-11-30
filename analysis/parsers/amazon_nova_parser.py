"""
Parser for Amazon Nova agent format trajectories.

Handles: 20250527_amazon.nova-premier-v1.0

Format: .log files with JSON lines containing iteration-based structure with
`response` strings that embed `<execute>...</execute>` blocks.
"""

import json
import re
from pathlib import Path
from typing import List, Dict, Any, Tuple

from .base import BaseParser, Turn, ActionType


class AmazonNovaParser(BaseParser):
    """Parser for Amazon Nova agent trajectory format."""

    format_type = "amazon_nova"

    COMPATIBLE_MODELS = ['amazon.nova']

    def can_parse(self, file_path: Path, data: Any = None) -> bool:
        """Check if file is Amazon Nova format."""
        if file_path.suffix != '.log':
            return False

        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                first_line = f.readline()

            data = json.loads(first_line)
            return isinstance(data, dict) and 'iteration' in data and 'input' in data and 'response' in data
        except (json.JSONDecodeError, IOError):
            return False

    def parse_file(self, file_path: Path) -> Tuple[List[Turn], Dict[str, Any]]:
        """Parse Amazon Nova format trajectory file."""
        turns = []
        turn_id = 0
        exit_status = ''

        # Extract prompt and system_prompt
        prompt = ""
        system_prompt = ""

        entries = []
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(data, dict):
                    entries.append(data)

        for idx, data in enumerate(entries):
            input_messages = data.get('input', [])
            for msg in input_messages:
                if not isinstance(msg, dict):
                    continue

                role = msg.get('role', '')
                content = msg.get('content', '')

                if role == 'system' and content and not system_prompt:
                    system_prompt = content
                elif role == 'user' and content and not prompt:
                    prompt = content

            response = data.get('response', '')
            if not isinstance(response, str) or not response:
                continue

            turn_input = self._extract_iteration_input(input_messages)
            next_messages = entries[idx + 1].get('input', []) if idx + 1 < len(entries) else []
            observation = self._extract_iteration_input(next_messages)
            action_turns = self._extract_actions(response, turn_id, turn_input, observation)
            turns.extend(action_turns)
            turn_id += len(action_turns)
            if any(turn.action == 'submit' for turn in action_turns):
                exit_status = 'submitted'

        return turns, {
            'format_type': self.format_type,
            'exit_status': exit_status,
            'patch': '',
            'prompt': prompt,
            'system_prompt': system_prompt,
        }

    def _extract_actions(self, content: str, start_id: int, turn_input: str, observation: str) -> List[Turn]:
        """Extract actions from XML-tagged content in chronological order."""
        execute_match = re.search(r'<execute>(.*?)</execute>', content, re.DOTALL | re.IGNORECASE)
        if not execute_match:
            return []
        body = execute_match.group(1)
        thought = self._extract_scratchpad(content)

        action_patterns = [
            (r'<open_file>\s*<file_path>([^<]+)</file_path>\s*</open_file>', 'open_file'),
            (r'<close_file>\s*<file_path>([^<]+)</file_path>\s*</close_file>', 'close_file'),
            (r'<create_file>\s*<file_path>([^<]+)</file_path>.*?</create_file>', 'create_file'),
            (r'<select_code_chunks>\s*<file_path>([^<]+)</file_path>.*?</select_code_chunks>', 'select_code_chunks'),
            (r'<deselect_code_chunks>\s*<file_path>([^<]+)</file_path>.*?</deselect_code_chunks>', 'deselect_code_chunks'),
            (r'<find_and_replace_code>\s*<file_path>([^<]+)</file_path>.*?</find_and_replace_code>', 'find_and_replace_code'),
            (r'<close_unselected>\s*</close_unselected>', 'close_unselected'),
            (r'<complete/>', 'complete'),
        ]

        # Collect all matches with positions for chronological ordering
        all_matches = []
        for pattern, action_type in action_patterns:
            for match in re.finditer(pattern, body, re.DOTALL | re.IGNORECASE):
                all_matches.append((match.start(), match, action_type))

        # Sort by position in content (chronological order)
        all_matches.sort(key=lambda x: x[0])

        turns = []
        turn_id = start_id

        for idx, (pos, match, action_type) in enumerate(all_matches):
            if action_type == 'complete':
                action = 'submit'
            else:
                arg = match.group(1).strip() if match.lastindex else ''
                action = self._normalize_action(action_type, arg)

            response_raw = content

            turn = Turn(
                turn_id=turn_id,
                input=turn_input,
                response=response_raw,
                thought=thought,
                action=action,
                observation=observation,
            )

            # Classify action type
            if action_type in ('open_file', 'select_code_chunks'):
                turn.action_type = ActionType.EXPLORATION
            elif action_type in ('create_file', 'find_and_replace_code'):
                turn.action_type = ActionType.MODIFICATION
            elif action_type in ('close_file', 'deselect_code_chunks', 'close_unselected', 'complete'):
                turn.action_type = ActionType.UTILITY
            else:
                turn.action_type = self.classifier.classify(action)

            turns.append(turn)
            turn_id += 1

        return turns

    def _extract_scratchpad(self, content: str) -> str:
        """Extract reasoning text from the scratchpad block."""
        match = re.search(r'<scratchpad>(.*?)</scratchpad>', content, re.DOTALL | re.IGNORECASE)
        return match.group(1).strip() if match else ''

    def _extract_iteration_input(self, input_messages: List[Dict[str, Any]]) -> str:
        """Extract the most relevant user-visible input for an iteration."""
        parts = []
        for msg in input_messages:
            if not isinstance(msg, dict):
                continue
            role = msg.get('role', '')
            content = msg.get('content', '')
            if role in ('user', 'tool') and content:
                parts.append(str(content))
        if parts:
            return parts[-1]
        return ''

    def _normalize_action(self, action_type: str, arg: str) -> str:
        """Map execute-block actions to classifiable command-like strings."""
        if action_type == 'open_file':
            return f"cat {arg}".strip()
        if action_type == 'close_file':
            return f"close_file {arg}".strip()
        if action_type == 'create_file':
            return f"create {arg}".strip()
        if action_type == 'select_code_chunks':
            return f"select_code {arg}".strip()
        if action_type == 'deselect_code_chunks':
            return f"deselect_code {arg}".strip()
        if action_type == 'find_and_replace_code':
            return f"edit {arg}".strip()
        if action_type == 'close_unselected':
            return 'close_unselected'
        return f"{action_type} {arg}".strip()

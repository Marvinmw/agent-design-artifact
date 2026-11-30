"""
Parser for EPAM v3 format trajectories (.traj files with attempt structure).

Handles: 20250228_epam-ai-run-claude-3-5-sonnet, 20250720_Lingxi-v1.5, 20251014_Lingxi_kimi_k2

Format: .traj JSON files with attempt_N structure containing traj dict with UUID keys.
"""

import json
import re
from pathlib import Path
from typing import List, Dict, Any, Tuple

from .base import BaseParser, Turn, ActionType


class EPAMv3Parser(BaseParser):
    """Parser for EPAM v3 / Lingxi trajectory format."""

    format_type = "epam_v3"

    COMPATIBLE_MODELS = ['epam-ai-run', 'Lingxi']

    def can_parse(self, file_path: Path, data: Any = None) -> bool:
        """Check if file is EPAM v3 format."""
        if file_path.suffix != '.traj':
            return False

        if data is None:
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
            except (json.JSONDecodeError, IOError):
                return False

        # Check for attempt_N structure with traj containing UUID keys
        if isinstance(data, dict):
            if 'attempt_1' in data:
                attempt = data['attempt_1']
                if isinstance(attempt, dict) and 'traj' in attempt:
                    traj = attempt['traj']
                    if isinstance(traj, dict):
                        # Check if keys look like UUIDs
                        for key in list(traj.keys())[:1]:
                            if len(key) == 36 and '-' in key:
                                return True
        return False

    def parse_file(self, file_path: Path) -> Tuple[List[Turn], Dict[str, Any]]:
        """Parse EPAM v3 format trajectory file."""
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        turns = []
        turn_id = 0

        # Find best attempt
        best_attempt = data.get('best_attempt', 'attempt_1')
        attempt_data = data.get(best_attempt, data.get('attempt_1', {}))

        if not attempt_data or 'traj' not in attempt_data:
            return [], {'format_type': self.format_type, 'prompt': '', 'system_prompt': ''}

        traj = attempt_data['traj']

        # Process entries in order (UUIDs as keys)
        entries = []
        for uuid_key, entry in traj.items():
            if isinstance(entry, dict) and 'author_name' in entry:
                entries.append(entry)

        # Extract prompt and system_prompt from first Thoughts entry
        prompt_text = ''
        system_prompt = ''
        for entry in entries:
            author = entry.get('author_name', '')
            message = entry.get('message', '')
            if author == 'Thoughts' and message and not prompt_text:
                prompt_text = message
                break

        current_thought = ""
        current_action = ""
        current_response = ""

        for entry in entries:
            author = entry.get('author_name', '')
            message = entry.get('message', '')

            if author == 'Thoughts':
                current_thought = message if message else ''
                current_response = message if message else ''

            elif author in ('Str Replace Editor', 'Run Command Line Tool', 'Execute Bash'):
                # Parse the action from message
                # Format: **Input:** {...} **Result:** ...
                action = ""
                observation = ""

                input_match = re.search(r'\*\*Input:\*\*\s*(\{[^}]+\}|\S+)', message)
                if input_match:
                    input_str = input_match.group(1)
                    try:
                        input_data = json.loads(input_str.replace("'", '"'))
                        if 'command' in input_data:
                            action = input_data['command']
                        elif 'path' in input_data:
                            cmd = input_data.get('command', 'view')
                            action = f"{cmd} {input_data['path']}"
                    except (json.JSONDecodeError, ValueError):
                        action = input_str

                result_match = re.search(r'\*\*Result:\*\*\s*(.*)', message, re.DOTALL)
                if result_match:
                    observation = result_match.group(1).strip()

                if action:
                    turn = Turn(
                        turn_id=turn_id,
                        response=current_response,
                        thought=current_thought,
                        action=action,
                        observation=observation,
                    )
                    turn.action_type = self.classifier.classify(action)
                    turns.append(turn)
                    turn_id += 1
                    current_thought = ""
                    current_response = ""

        # Extract patch from checks if available
        patch = ""
        checks = attempt_data.get('checks', {})

        return turns, {
            'format_type': self.format_type,
            'exit_status': '',
            'patch': patch,
            'prompt': prompt_text,
            'system_prompt': system_prompt,
        }

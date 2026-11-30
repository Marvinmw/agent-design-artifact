"""
Parser for learn_by_interact agent format trajectories.

Handles: 20250110_learn_by_interact_claude3.5

Format: JSON files with list of strings containing <execute_bash>/<execute_ipython> tags.
"""

import json
import re
from pathlib import Path
from typing import List, Dict, Any, Tuple

from .base import BaseParser, Turn, ActionType


class LearnByInteractParser(BaseParser):
    """Parser for learn_by_interact agent trajectory format."""

    format_type = "learn_by_interact"

    COMPATIBLE_MODELS = ['learn_by_interact']

    def can_parse(self, file_path: Path, data: Any = None) -> bool:
        """Check if file is learn_by_interact format."""
        if file_path.suffix != '.json':
            return False

        if data is None:
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
            except (json.JSONDecodeError, IOError):
                return False

        # Check for list of strings with execute tags
        if isinstance(data, list) and data:
            if isinstance(data[0], str):
                # Check for execute tags in first few items
                sample = ' '.join(data[:3])
                return '<execute_bash>' in sample or '<execute_ipython>' in sample
        return False

    def parse_file(self, file_path: Path) -> Tuple[List[Turn], Dict[str, Any]]:
        """Parse learn_by_interact format trajectory file."""
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        turns = []
        turn_id = 0

        # Extract prompt and system_prompt from the data
        prompt = ""
        system_prompt = ""
        # First entry often contains the task description or system prompt
        if data and isinstance(data[0], str):
            first_entry = data[0]
            if '<execute_bash>' not in first_entry and '<execute_ipython>' not in first_entry:
                prompt = first_entry
            else:
                # Extract text before the first execute block as prompt
                first_exec = first_entry.find('<execute_')
                if first_exec > 0:
                    prompt = first_entry[:first_exec].strip()

        prev_observation = prompt

        for i, entry in enumerate(data):
            if not isinstance(entry, str):
                continue

            # Extract execute_bash blocks
            bash_pattern = r'<execute_bash>\s*(.*?)\s*</execute_bash>'
            bash_matches = re.findall(bash_pattern, entry, re.DOTALL)

            # Extract execute_ipython blocks
            ipython_pattern = r'<execute_ipython>\s*(.*?)\s*</execute_ipython>'
            ipython_matches = re.findall(ipython_pattern, entry, re.DOTALL)

            # Check if this entry has no execute blocks (could be an observation)
            if not bash_matches and not ipython_matches:
                # This entry is likely an observation from the previous turn
                if turns:
                    turns[-1].observation = entry
                prev_observation = entry
                continue

            # Extract thought (text before the execute block)
            thought = ""
            first_exec = entry.find('<execute_')
            if first_exec > 0:
                thought = entry[:first_exec].strip()

            # Create turns for bash commands
            for cmd in bash_matches:
                cmd = cmd.strip()
                if cmd:
                    turn = Turn(
                        turn_id=turn_id,
                        input=prev_observation,
                        response=entry,
                        thought=thought,
                        action=cmd,
                        observation='',
                    )
                    turn.action_type = self.classifier.classify(cmd)
                    turns.append(turn)
                    turn_id += 1
                    thought = ""  # Only use thought for first action

            # Create turns for ipython commands
            for cmd in ipython_matches:
                cmd = cmd.strip()
                if cmd:
                    # IPython commands are often function calls
                    turn = Turn(
                        turn_id=turn_id,
                        input=prev_observation,
                        response=entry,
                        thought=thought,
                        action=cmd,
                        observation='',
                    )
                    # Classify based on function name
                    if 'open_file' in cmd or 'search' in cmd or 'find' in cmd:
                        turn.action_type = ActionType.EXPLORATION
                    elif 'edit' in cmd or 'replace' in cmd or 'create' in cmd:
                        turn.action_type = ActionType.MODIFICATION
                    else:
                        turn.action_type = self.classifier.classify(cmd)
                    turns.append(turn)
                    turn_id += 1
                    thought = ""

        return turns, {
            'format_type': self.format_type,
            'exit_status': '',
            'patch': '',
            'prompt': prompt,
            'system_prompt': system_prompt,
        }

"""
Parser for Skywork format trajectories.

Handles: 20250616_Skywork-SWE-32B, 20250616_Skywork-SWE-32B+TTS_Bo8

Format: {instance_id, messages: [{role, content}]}
"""

import json
from pathlib import Path
from typing import List, Dict, Any, Tuple

from .base import BaseParser, Turn, ActionType


class SkyworkParser(BaseParser):
    """Parser for Skywork trajectory format."""

    format_type = "skywork"

    # Models that use this format
    COMPATIBLE_MODELS = [
        'Skywork-SWE',
    ]

    def can_parse(self, file_path: Path, data: Any = None) -> bool:
        """Check if file is Skywork format."""
        if file_path.suffix != '.json':
            return False

        if data is None:
            try:
                with open(file_path, encoding='utf-8', errors='replace') as f:
                    data = json.load(f)
            except (json.JSONDecodeError, IOError):
                return False

        # Skywork is a dict with instance_id and messages
        if not isinstance(data, dict):
            return False

        return 'instance_id' in data and 'messages' in data

    def parse_file(self, file_path: Path) -> Tuple[List[Turn], Dict[str, Any]]:
        """Parse Skywork format trajectory file."""
        with open(file_path, encoding='utf-8', errors='replace') as f:
            data = json.load(f)

        messages = data.get('messages', [])
        turns = []
        turn_id = 0
        current_thought = ""
        current_action = ""
        current_response = ""  # Full raw assistant message content
        last_observation = ""  # Tracks previous observation (input for next turn)

        # Extract system_prompt and prompt from the messages
        system_prompt = ""
        prompt = ""
        for msg in messages:
            role = msg.get('role', '')
            if role == 'system' and not system_prompt:
                system_prompt = self._normalize_content(msg.get('content', ''))
            elif role == 'user' and not prompt:
                prompt = self._normalize_content(msg.get('content', ''))
            if system_prompt and prompt:
                break
        # If no system message found, still try to get prompt
        if not prompt:
            for msg in messages:
                if msg.get('role') == 'user':
                    prompt = self._normalize_content(msg.get('content', ''))
                    break

        for msg in messages:
            role = msg.get('role', '')
            content = self._normalize_content(msg.get('content', ''))

            if role == 'assistant':
                # Capture the full raw assistant message as response
                current_response = content

                # Extract thought and action from content
                thought, action = self._extract_thought_action(content)
                current_thought = thought if thought else content
                if action:
                    current_action = action
                else:
                    current_action = ""

            elif role == 'user' and current_action:
                # User message after assistant is observation
                # Skip initial task descriptions
                if not content.startswith('<pr_description>') and not content.startswith('<instructions>'):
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
                # Track user message as potential input for the next turn
                last_observation = content

        # Flush pending final turn (trajectory ended with assistant message)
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
            'instance_id': data.get('instance_id', ''),
            'prompt': prompt,
            'system_prompt': system_prompt,
        }

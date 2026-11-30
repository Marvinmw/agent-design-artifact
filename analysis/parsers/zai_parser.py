"""
Parser for ZAI agent format trajectories.

Handles: 20250728_zai_glm4-5, 20250930_zai_glm4-6

Format: JSON files with history list containing action/message entries.
"""

import json
import re
from pathlib import Path
from typing import List, Dict, Any, Tuple

from .base import BaseParser, Turn, ActionType


class ZAIParser(BaseParser):
    """Parser for ZAI agent trajectory format."""

    format_type = "zai"

    COMPATIBLE_MODELS = ['zai_glm']

    def can_parse(self, file_path: Path, data: Any = None) -> bool:
        """Check if file is ZAI format."""
        if file_path.suffix != '.json':
            return False

        if data is None:
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
            except (json.JSONDecodeError, IOError):
                return False

        # Check for history list with action/message structure
        if isinstance(data, dict):
            if 'history' in data:
                history = data['history']
                if isinstance(history, list) and history:
                    first = history[0]
                    if isinstance(first, dict) and 'action' in first:
                        return True
        return False

    def parse_file(self, file_path: Path) -> Tuple[List[Turn], Dict[str, Any]]:
        """Parse ZAI format trajectory file."""
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        turns = []
        turn_id = 0

        history = data.get('history', [])
        pending_input = ''

        # Extract prompt and system_prompt from initial entries
        prompt_text = ''
        system_prompt = ''
        for entry in history:
            if not isinstance(entry, dict):
                continue
            action = entry.get('action', '')
            message = entry.get('message', '')
            source = entry.get('source', '')
            args = entry.get('args', {})
            if action in ('system', 'SystemAction') and message and not system_prompt:
                system_prompt = message
            elif action in ('message', 'MessageAction') and message:
                if source == 'system' and not system_prompt:
                    system_prompt = message
                elif source == 'user' and not prompt_text:
                    prompt_text = message
                    pending_input = message
                elif not prompt_text and isinstance(args, dict):
                    content = args.get('content', '')
                    if content:
                        prompt_text = content
                        pending_input = content
            if prompt_text:
                break

        for idx, entry in enumerate(history):
            if not isinstance(entry, dict):
                continue

            action = entry.get('action', '')
            message = entry.get('message', '')
            source = entry.get('source', '')

            # Skip non-action entries
            if not action or action in ('message', 'MessageAction'):
                continue

            # Extract action details
            action_str = action
            thought = ""
            observation = ""

            # Check for args in the entry
            if 'args' in entry:
                args = entry['args']
                if isinstance(args, dict):
                    if 'command' in args:
                        action_str = args['command']
                    elif 'path' in args:
                        action_str = f"view {args['path']}"
                    if 'thought' in args:
                        thought = args['thought']

            # Check for observation in subsequent entry or in this entry
            if 'observation' in entry:
                observation = str(entry['observation'])
            elif 'content' in entry:
                observation = str(entry['content'])
            elif idx + 1 < len(history):
                next_entry = history[idx + 1]
                if isinstance(next_entry, dict):
                    next_obs = next_entry.get('content') or next_entry.get('message') or next_entry.get('observation')
                    if next_obs and next_entry.get('source') in ('environment', 'tool', 'agent'):
                        observation = str(next_obs)

            # Build raw response from entry for Turn.response
            raw_response = json.dumps(entry) if entry else ''

            if action_str and action_str not in ('message', 'MessageAction'):
                turn = Turn(
                    turn_id=turn_id,
                    input=pending_input,
                    response=raw_response,
                    thought=thought or (message if message else ''),
                    action=action_str,
                    observation=observation,
                )
                turn.action_type = self.classifier.classify(action_str)
                turns.append(turn)
                turn_id += 1
                if observation:
                    pending_input = observation

        return turns, {
            'format_type': self.format_type,
            'exit_status': '',
            'patch': '',
            'prompt': prompt_text,
            'system_prompt': system_prompt,
        }

"""
Parser for Composio v2 format trajectories.

Handles: 20241025_composio_swekit

Format: JSON files with list structure (different from langchain format).
"""

import json
import re
from pathlib import Path
from typing import List, Dict, Any, Tuple

from .base import BaseParser, Turn, ActionType


class ComposioV2Parser(BaseParser):
    """Parser for Composio v2 trajectory format."""

    format_type = "composio_v2"

    COMPATIBLE_MODELS = ['composio']

    def can_parse(self, file_path: Path, data: Any = None) -> bool:
        """Check if file is Composio v2 format."""
        if file_path.suffix != '.json':
            return False

        if data is None:
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
            except (json.JSONDecodeError, IOError):
                return False

        # Composio v2 has a simple list structure (not nested langchain format)
        if isinstance(data, list) and len(data) > 0:
            first = data[0]
            # Check it's NOT the langchain format (which has nested lists with 'lc' keys)
            if isinstance(first, dict) and 'lc' not in first:
                # Check for composio-specific structure
                # Must have action/tool/message but NOT swe-agent history patterns
                has_composio_keys = 'action' in first or 'tool' in first or 'message' in first
                is_frog = 'step_idx' in first and 'thought' in first and 'observation' in first
                # Exclude SWE-agent format (has 'role' and 'content' with specific patterns)
                is_sweagent = 'role' in first and 'content' in first
                # Exclude OpenHands format (has specific action keys)
                is_openhands = 'args' in first and 'observation' in first and 'action' in first

                return has_composio_keys and not is_sweagent and not is_openhands and not is_frog
            elif isinstance(first, list):
                # Langchain format - let the other parser handle it
                return False
        return False

    def parse_file(self, file_path: Path) -> Tuple[List[Turn], Dict[str, Any]]:
        """Parse Composio v2 format trajectory file."""
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        turns = []
        turn_id = 0

        # Extract prompt and system_prompt from initial entries
        prompt_text = ''
        system_prompt = ''
        for entry in data:
            if not isinstance(entry, dict):
                continue
            role = entry.get('role', '')
            if role == 'system' and not system_prompt:
                system_prompt = entry.get('content', entry.get('message', ''))
                if isinstance(system_prompt, dict):
                    system_prompt = str(system_prompt)
            elif role == 'user' and not prompt_text:
                prompt_text = entry.get('content', entry.get('message', ''))
                if isinstance(prompt_text, dict):
                    prompt_text = str(prompt_text)
            # Also check for thought/message entries as initial prompt
            if not prompt_text:
                thought = entry.get('thought', entry.get('reasoning', ''))
                if thought and isinstance(thought, str) and len(thought) > 50:
                    prompt_text = thought
                    break

        for entry in data:
            if not isinstance(entry, dict):
                continue

            turn = self._parse_entry(entry, turn_id)
            if turn:
                turns.append(turn)
                turn_id += 1

        return turns, {
            'format_type': self.format_type,
            'exit_status': '',
            'patch': '',
            'prompt': prompt_text if isinstance(prompt_text, str) else str(prompt_text),
            'system_prompt': system_prompt if isinstance(system_prompt, str) else str(system_prompt),
        }

    def _parse_entry(self, entry: Dict, turn_id: int) -> Turn:
        """Parse a single entry."""
        action = entry.get('action', entry.get('tool', entry.get('command', '')))
        thought = entry.get('thought', entry.get('reasoning', entry.get('rationale', '')))
        observation = entry.get('observation', entry.get('output', entry.get('result', '')))

        # Handle message-based entries
        if not action and 'message' in entry:
            msg = entry['message']
            if isinstance(msg, dict):
                action = msg.get('action', msg.get('tool', ''))
                thought = msg.get('thought', thought)
            elif isinstance(msg, str):
                # Try to extract action from message
                action_match = re.search(r'(?:executing|running|calling)[\s:]+(\S+)', msg, re.I)
                if action_match:
                    action = action_match.group(1)
                else:
                    action = msg[:200]

        # Handle args/params
        args = entry.get('args', entry.get('parameters', entry.get('input', {})))
        if isinstance(args, dict):
            if 'command' in args:
                action = args['command']
            elif 'path' in args and action:
                action = f"{action} {args['path']}"

        if not action:
            return None

        # Build raw response from entry for Turn.response
        raw_response = json.dumps(entry) if entry else ''

        turn = Turn(
            turn_id=turn_id,
            response=raw_response,
            thought=str(thought) if thought else '',
            action=str(action),
            observation=str(observation) if observation else '',
        )
        turn.action_type = self.classifier.classify(str(action))
        return turn

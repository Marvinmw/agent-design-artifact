"""
Parser for Lingma agent v2 format trajectories.

Handles: 20241002_lingma-agent_lingma-swe-gpt-72b, 20241002_lingma-agent_lingma-swe-gpt-7b

Format: Subdirectory with *_agent.json file containing conversation history.
"""

import json
import re
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional

from .base import BaseParser, Turn, ActionType


class LingmaV2Parser(BaseParser):
    """Parser for Lingma agent v2 trajectory format."""

    format_type = "lingma_v2"

    COMPATIBLE_MODELS = ['lingma-agent']

    def can_parse(self, file_path: Path, data: Any = None) -> bool:
        """Check if directory contains Lingma v2 format."""
        if not file_path.is_dir():
            return False

        # Look for *_agent.json file
        agent_files = list(file_path.glob('*_agent.json'))
        if not agent_files:
            return False

        # Validate structure: must be a list of {role, content} messages
        # or a dict with 'messages'/'history' key containing such a list.
        # This prevents false matches on Cortexa's numbered agent files.
        try:
            with open(agent_files[0], 'r', encoding='utf-8') as f:
                data = json.load(f)

            if isinstance(data, list):
                # Must have at least one dict with 'role' key
                return any(isinstance(m, dict) and 'role' in m for m in data[:10])
            elif isinstance(data, dict):
                return 'messages' in data or 'history' in data
            return False
        except (json.JSONDecodeError, IOError):
            return False

    def parse_directory(self, dir_path: Path) -> Tuple[List[Turn], Dict[str, Any]]:
        """Parse Lingma v2 format directory."""
        # Find agent.json file
        agent_files = list(dir_path.glob('*_agent.json'))
        if not agent_files:
            return [], {'format_type': self.format_type}

        agent_file = agent_files[0]

        try:
            with open(agent_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
        except (json.JSONDecodeError, IOError):
            return [], {'format_type': self.format_type}

        turns = []
        turn_id = 0

        # Handle different structures
        messages = []
        if isinstance(data, list):
            messages = data
        elif isinstance(data, dict):
            if 'messages' in data:
                messages = data['messages']
            elif 'history' in data:
                messages = data['history']

        # Extract prompt and system_prompt
        prompt = ""
        system_prompt = ""
        if isinstance(data, dict):
            system_prompt = data.get('system_prompt', '') or data.get('system', '')
            prompt = data.get('prompt', '') or data.get('task', '')
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            role = msg.get('role', '')
            content = msg.get('content', '')
            if role == 'system' and not system_prompt:
                system_prompt = content
            elif role == 'user' and not prompt:
                prompt = content

        current_input = ""

        for msg in messages:
            if not isinstance(msg, dict):
                continue

            role = msg.get('role', '')
            content = msg.get('content', '')

            if role == 'assistant' and content:
                # Extract thought and action from assistant message
                thought, action = self._extract_thought_action(content)

                if action:
                    turn = Turn(
                        turn_id=turn_id,
                        input=current_input,
                        response=content,
                        thought=thought,
                        action=action,
                        observation='',
                    )
                    turn.action_type = self.classifier.classify(action)
                    turns.append(turn)
                    turn_id += 1

            elif role in ('tool', 'function', 'observation') and turns:
                # Add observation to last turn (append if already has one)
                new_obs = content if content else ''
                existing = turns[-1].observation
                if existing and new_obs:
                    turns[-1].observation = existing + '\n' + new_obs
                elif new_obs:
                    turns[-1].observation = new_obs

            elif role == 'user':
                current_input = content

        return turns, {
            'format_type': self.format_type,
            'exit_status': '',
            'patch': '',
            'prompt': prompt,
            'system_prompt': system_prompt,
        }

    def parse_file(self, file_path: Path) -> Tuple[List[Turn], Dict[str, Any]]:
        """Parse file - delegates to parse_directory for parent."""
        if file_path.is_dir():
            return self.parse_directory(file_path)
        return [], {'format_type': self.format_type}

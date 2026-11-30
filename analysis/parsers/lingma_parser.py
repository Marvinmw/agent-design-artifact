"""
Parser for Lingma Agent format trajectories.

Handles: 20240918_lingma-agent_*, 20241002_lingma-agent_*

Structure: trajs/<instance_id>/
  - debug_agent_write_patch_1.json  (chat format)

The JSON file contains a list of [{role, content}] messages.
"""

import json
from pathlib import Path
from typing import List, Dict, Any, Tuple

from .base import BaseParser, Turn, ActionType


class LingmaParser(BaseParser):
    """Parser for Lingma Agent trajectory format."""

    format_type = "lingma"

    COMPATIBLE_MODELS = ['lingma-agent']

    def can_parse(self, file_path: Path, data: Any = None) -> bool:
        """Check if this is a Lingma directory."""
        if file_path.is_file():
            return False

        # Check for debug_agent_write_patch file
        for f in file_path.iterdir():
            if f.name.startswith('debug_agent') and f.suffix == '.json':
                return True
        return False

    def parse_directory(self, dir_path: Path) -> Tuple[List[Turn], Dict[str, Any]]:
        """Parse Lingma directory structure."""
        turns = []
        turn_id = 0

        # Find the main trajectory file
        traj_file = None
        for f in dir_path.iterdir():
            if f.name.startswith('debug_agent') and f.suffix == '.json':
                traj_file = f
                break

        if not traj_file:
            return [], {'format_type': self.format_type}

        try:
            with open(traj_file, encoding='utf-8', errors='replace') as f:
                data = json.load(f)
        except (json.JSONDecodeError, IOError):
            return [], {'format_type': self.format_type}

        if not isinstance(data, list):
            return [], {'format_type': self.format_type}

        # Extract prompt and system_prompt from the conversation
        prompt = ""
        system_prompt = ""
        for msg in data:
            role = msg.get('role', '')
            content = msg.get('content', '')
            if isinstance(content, list):
                content = ' '.join(c.get('text', str(c)) if isinstance(c, dict) else str(c) for c in content)
            if role == 'system' and not system_prompt:
                system_prompt = content
            elif role == 'user' and not prompt:
                prompt = content

        current_thought = ""
        current_action = ""
        current_response = ""
        current_input = ""

        for msg in data:
            role = msg.get('role', '')
            content = msg.get('content', '')

            if isinstance(content, list):
                content = ' '.join(c.get('text', str(c)) if isinstance(c, dict) else str(c) for c in content)

            if role == 'assistant':
                current_response = content
                thought, action = self._extract_thought_action(content)
                current_thought = thought if thought else content
                if action:
                    current_action = action
                else:
                    current_action = ""

            elif role == 'user' and current_action:
                # Skip system prompts
                if not content.startswith('You are') and len(content) > 20:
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
                # Track user message as input for the next turn
                current_input = content

            elif role == 'user':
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

        return turns, {
            'format_type': self.format_type,
            'exit_status': '',
            'patch': '',
            'prompt': prompt,
            'system_prompt': system_prompt,
        }

    def parse_file(self, file_path: Path) -> Tuple[List[Turn], Dict[str, Any]]:
        """Parse - delegates to parse_directory for Lingma."""
        if file_path.is_dir():
            return self.parse_directory(file_path)
        return [], {'format_type': self.format_type}

"""
Parser for BlackboxAI agent format trajectories.

Handles: 20250110_blackboxai_agent_v1.1

Format: .log files with TASK:/ACTION:/OBSERVATION: sections separated by === lines.
"""

import re
from pathlib import Path
from typing import List, Dict, Any, Tuple

from .base import BaseParser, Turn, ActionType


class BlackboxParser(BaseParser):
    """Parser for BlackboxAI agent trajectory format."""

    format_type = "blackbox"

    COMPATIBLE_MODELS = ['blackboxai']

    def can_parse(self, file_path: Path, data: Any = None) -> bool:
        """Check if file is BlackboxAI format."""
        if file_path.suffix != '.log':
            return False

        try:
            with open(file_path, 'r', encoding='utf-8', errors='replace') as f:
                content = f.read(30000)

            # BlackboxAI has TASK:, ACTION:, OBSERVATION: markers
            return 'TASK:' in content and 'ACTION:' in content and 'OBSERVATION:' in content
        except Exception:
            return False

    def parse_file(self, file_path: Path) -> Tuple[List[Turn], Dict[str, Any]]:
        """Parse BlackboxAI format trajectory file."""
        with open(file_path, 'r', encoding='utf-8', errors='replace') as f:
            content = f.read()

        turns = []
        turn_id = 0

        # Extract prompt from TASK: section (first occurrence)
        prompt = ""
        system_prompt = ""
        task_match = re.search(r'TASK:\s*(.*?)(?====)', content, re.DOTALL)
        if task_match:
            prompt = task_match.group(1).strip()

        # Split by section separator (handle any length >= 10)
        sections = re.split(r'={10,}', content)

        current_thought = ""
        current_action = ""
        current_response = ""  # Full raw ACTION section content (the assistant's response)
        last_observation = ""  # Tracks previous observation (input for next turn)

        for section in sections:
            section = section.strip()
            if not section:
                continue

            if section.startswith('ACTION:'):
                # Extract thought and action from ACTION section
                action_content = section[7:].strip()
                current_response = action_content

                # Look for THOUGHT: and CODE:/COMMAND: markers
                thought_match = re.search(r'THOUGHT:\s*(.*?)(?=CODE:|COMMAND:|$)', action_content, re.DOTALL)
                code_match = re.search(r'(?:CODE|COMMAND):\s*(.*?)$', action_content, re.DOTALL)

                if thought_match:
                    current_thought = thought_match.group(1).strip()
                if code_match:
                    current_action = code_match.group(1).strip()
                elif not code_match and action_content:
                    # If no CODE marker, try to extract action from content
                    _, action = self._extract_thought_action(action_content)
                    if action:
                        current_action = action
                    else:
                        current_action = action_content

            elif section.startswith('OBSERVATION:'):
                # This completes a turn
                observation = section[12:].strip()

                if current_action:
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

        # Flush pending final turn (trajectory ended with ACTION but no OBSERVATION)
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

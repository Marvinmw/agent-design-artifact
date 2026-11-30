"""
Parser for Prometheus agent format trajectories.

Handles: 20250929_Prometheus_v1.2_gpt5, 20251015_Prometheus_v1.2.1_gpt5

Format: Structured log files with "Executing command:" and "Command output:" patterns.
"""

import re
from pathlib import Path
from typing import List, Dict, Any, Tuple

from .base import BaseParser, Turn, ActionType


class PrometheusParser(BaseParser):
    """Parser for Prometheus agent trajectory format."""

    format_type = "prometheus"

    COMPATIBLE_MODELS = ['Prometheus']

    def can_parse(self, file_path: Path, data: Any = None) -> bool:
        """Check if file is Prometheus format."""
        if file_path.suffix != '.log':
            return False

        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read(5000)

            # Prometheus has specific log patterns
            patterns = [
                'prometheus.docker',
                'Executing command:',
                'Command exit code:',
            ]
            return sum(1 for p in patterns if p in content) >= 2
        except Exception:
            return False

    def parse_file(self, file_path: Path) -> Tuple[List[Turn], Dict[str, Any]]:
        """Parse Prometheus format trajectory file."""
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()

        turns = []
        turn_id = 0

        # Extract prompt and system_prompt from log content
        # Prometheus logs often start with task description or context
        prompt = ""
        system_prompt = ""
        # Look for task/prompt in early log lines
        task_match = re.search(r'(?:Task|Problem|Issue):\s*(.*?)(?=\n\n|\nExecuting command:)', content, re.DOTALL | re.IGNORECASE)
        if task_match:
            prompt = task_match.group(1).strip()

        # Parse log lines
        lines = content.split('\n')

        current_thought = ""
        current_action = ""
        collecting_output = False
        output_lines = []
        last_observation = ""  # Tracks previous observation (input for next turn)

        for line in lines:
            # Look for command execution
            exec_match = re.search(r'Executing command:\s*(.+)$', line)
            if exec_match:
                # Save previous turn if we have one
                if current_action:
                    observation = '\n'.join(output_lines)
                    turn = Turn(
                        turn_id=turn_id,
                        input=last_observation,
                        response=current_action,
                        thought=current_thought,
                        action=current_action,
                        observation=observation,
                    )
                    turn.action_type = self._classify_action(current_action)
                    turns.append(turn)
                    turn_id += 1
                    last_observation = observation

                current_action = exec_match.group(1).strip()
                output_lines = []
                collecting_output = False
                current_thought = ""
                continue

            # Look for command output start
            if 'Command output:' in line:
                collecting_output = True
                # Get the rest after "Command output:"
                output_start = line.find('Command output:') + len('Command output:')
                rest = line[output_start:].strip()
                if rest:
                    output_lines.append(rest)
                continue

            # Look for command exit code (ends output collection)
            exit_match = re.search(r'Command exit code:\s*(\d+)', line)
            if exit_match:
                collecting_output = False
                continue

            # Look for reasoning/thought
            if '<reasoning>' in line:
                reasoning_match = re.search(r'<reasoning>(.*?)</reasoning>', line, re.DOTALL)
                if reasoning_match:
                    current_thought = reasoning_match.group(1).strip()
                continue

            # Collect output lines
            if collecting_output:
                # Remove timestamp prefix if present
                clean_line = re.sub(r'^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3} - .*? - \w+ - ', '', line)
                output_lines.append(clean_line)

            # Look for thought in context messages
            if 'Sending query to context provider' in line or 'context_message' in line:
                # Extract reasoning from the message
                msg_match = re.search(r'message["\']:\s*["\']([^"\']+)', line)
                if msg_match:
                    current_thought = msg_match.group(1)

        # Save last turn
        if current_action:
            observation = '\n'.join(output_lines) if output_lines else ''
            turn = Turn(
                turn_id=turn_id,
                input=last_observation,
                response=current_action,
                thought=current_thought,
                action=current_action,
                observation=observation,
            )
            turn.action_type = self._classify_action(current_action)
            turns.append(turn)

        return turns, {
            'format_type': self.format_type,
            'exit_status': '',
            'patch': '',
            'prompt': prompt,
            'system_prompt': system_prompt,
        }

    def _classify_action(self, action: str) -> ActionType:
        """Classify shell actions, including setup/version checks that regexes miss."""
        lowered = action.lower().strip()
        if lowered.startswith('. ') or lowered.startswith('source '):
            return ActionType.UTILITY
        if any(token in lowered for token in (
            'python -v',
            'python -v && pip -v',
            'python -v && pip list',
            'python setup.py install',
            'python setup.py develop',
            'python setup.py build_ext',
            'psql --version',
        )):
            return ActionType.UTILITY
        return self.classifier.classify(action)

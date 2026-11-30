"""
Parser for Frog format trajectories.

Handles: 20251110_frogboss-32b, 20251110_frogmini-14b

Format: [{step_idx, thought, action, observation, done, info, token_usage_*, llm_exec_time}]

Action format: XML-style function calls like:
<function=file_editor>
  <parameter=command>view</parameter>
  <parameter=path>/testbed</parameter>
</function>
"""

import json
import re
from pathlib import Path
from typing import List, Dict, Any, Tuple

from .base import BaseParser, Turn, ActionType


class FrogParser(BaseParser):
    """Parser for Frog trajectory format."""

    format_type = "frog"

    # Models that use this format
    COMPATIBLE_MODELS = [
        'frogboss', 'frogmini',
    ]

    def can_parse(self, file_path: Path, data: Any = None) -> bool:
        """Check if file is Frog format."""
        if file_path.suffix != '.json':
            return False

        if data is None:
            try:
                with open(file_path, encoding='utf-8', errors='replace') as f:
                    data = json.load(f)
            except (json.JSONDecodeError, IOError):
                return False

        # Frog is a list with step_idx, thought, action, observation
        if not isinstance(data, list) or len(data) == 0:
            return False

        first_item = data[0]
        if not isinstance(first_item, dict):
            return False

        # Check for Frog-specific keys
        return 'step_idx' in first_item and 'thought' in first_item and 'action' in first_item

    def _parse_xml_action(self, action: str) -> str:
        """
        Parse XML-style function call to extract the actual command.

        Example:
        <function=file_editor>
          <parameter=command>view</parameter>
          <parameter=path>/testbed</parameter>
        </function>
        -> "view /testbed"
        """
        # Extract function name
        func_match = re.search(r'<function=(\w+)>', action)
        if not func_match:
            return action

        func_name = func_match.group(1)

        # Extract command parameter
        cmd_match = re.search(r'<parameter=command>(.*?)</parameter>', action, re.DOTALL)
        cmd = cmd_match.group(1).strip() if cmd_match else ''

        # Extract path parameter
        path_match = re.search(r'<parameter=path>(.*?)</parameter>', action, re.DOTALL)
        path = path_match.group(1).strip() if path_match else ''

        # Build simplified action string
        if func_name == 'execute_bash':
            return cmd
        elif func_name == 'file_editor':
            return f"{cmd} {path}".strip()
        elif func_name == 'str_replace_editor':
            return f"str_replace {path}".strip() if cmd == 'str_replace' else f"{cmd} {path}".strip()
        else:
            return f"{func_name}: {cmd} {path}".strip()

    def parse_file(self, file_path: Path) -> Tuple[List[Turn], Dict[str, Any]]:
        """Parse Frog format trajectory file."""
        with open(file_path, encoding='utf-8', errors='replace') as f:
            data = json.load(f)

        turns = []
        total_exec_time = 0.0

        # Extract prompt and system_prompt from first step's info or metadata
        prompt = ""
        system_prompt = ""
        if data and isinstance(data[0], dict):
            info = data[0].get('info', {})
            if isinstance(info, dict):
                prompt = info.get('prompt', '') or info.get('task', '') or info.get('problem_statement', '')
                system_prompt = info.get('system_prompt', '') or info.get('system', '')

        prev_observation = ""

        for step in data:
            exec_time = step.get('llm_exec_time', 0.0)
            total_exec_time += exec_time

            # Parse XML action to simpler format
            raw_action = step.get('action', '')
            action = self._parse_xml_action(raw_action)

            # The raw assistant response includes both thought and action
            raw_thought = step.get('thought', '')
            raw_observation = step.get('observation', '')
            response_raw = raw_thought + '\n' + raw_action if raw_thought else raw_action

            turn = Turn(
                turn_id=step.get('step_idx', len(turns)),
                input=prev_observation,
                response=response_raw,
                thought=raw_thought,
                action=action,
                observation=raw_observation,
                execution_time=exec_time,
            )
            turn.action_type = self.classifier.classify(turn.action)
            turns.append(turn)
            prev_observation = raw_observation

        return turns, {
            'format_type': self.format_type,
            'exit_status': 'done' if data and data[-1].get('done', False) else '',
            'patch': '',
            'total_exec_time': total_exec_time,
            'prompt': prompt,
            'system_prompt': system_prompt,
        }

"""
Parser for SWE-Agent format trajectories.

Handles: 20240402_sweagent_*, 20240620_sweagent_*, 20240728_sweagent_*,
         20250511_sweagent_*, 20250804_codesweep_sweagent_*, 20240824_gru, 20241208_gru

Format: {environment, trajectory: [{action, observation, thought, response, state}], history, info}
"""

import json
from pathlib import Path
from typing import List, Dict, Any, Tuple

from .base import BaseParser, Turn, ActionType


class SWEAgentParser(BaseParser):
    """Parser for SWE-Agent trajectory format."""

    format_type = "sweagent"

    # Models that use this format
    COMPATIBLE_MODELS = [
        'sweagent_claude3opus', 'sweagent_gpt4', 'sweagent_claude3.5sonnet',
        'sweagent_gpt4o', 'sweagent_lm_32b', 'codesweep_sweagent',
        '_gru',  # GRU uses same format
    ]

    def can_parse(self, file_path: Path, data: Any = None) -> bool:
        """Check if file is SWE-Agent format."""
        if file_path.suffix != '.traj' and not file_path.name.endswith('.traj.json'):
            return False

        if data is None:
            try:
                with open(file_path, encoding='utf-8', errors='replace') as f:
                    data = json.load(f)
            except (json.JSONDecodeError, IOError):
                return False

        # Check for SWE-Agent structure
        if not isinstance(data, dict):
            return False

        return 'trajectory' in data and isinstance(data.get('trajectory'), list)

    def _extract_prompt_info(self, data: Dict) -> Tuple[str, str]:
        """Extract system_prompt and task prompt from history or trajectory."""
        system_prompt = ""
        prompt = ""

        history = data.get('history', [])
        for msg in history:
            role = msg.get('role', '')
            content = msg.get('content', '')
            if isinstance(content, list):
                content = '\n'.join(
                    c.get('text', str(c)) if isinstance(c, dict) else str(c)
                    for c in content
                )
            if role == 'system' and not system_prompt:
                system_prompt = content
            elif role == 'user' and not prompt:
                prompt = content
                break

        if not prompt:
            trajectory = data.get('trajectory', [])
            if trajectory:
                query = trajectory[0].get('query', '')
                if isinstance(query, str) and query:
                    prompt = query
                else:
                    for step in trajectory:
                        if not isinstance(step, dict):
                            continue
                        issue_desc = step.get('issue_description', '')
                        if isinstance(issue_desc, str) and issue_desc.strip():
                            prompt = issue_desc
                            break

        return system_prompt, prompt

    def _extract_nested_steps(self, obj: Any) -> List[Dict[str, Any]]:
        """Recursively extract nested SWE-agent step dicts from arbitrary JSON."""
        steps: List[Dict[str, Any]] = []
        if isinstance(obj, dict):
            traj = obj.get('trajectory')
            if isinstance(traj, list):
                for step in traj:
                    if not isinstance(step, dict):
                        continue
                    if any(k in step for k in ('action', 'observation', 'thought', 'response', 'query')):
                        steps.append(step)
                    else:
                        steps.extend(self._extract_nested_steps(step))

                # Use the explicit trajectory to avoid collecting duplicate steps from sibling fields.
                return steps

            for k, v in obj.items():
                if k == 'trajectory':
                    continue
                if isinstance(v, (dict, list)):
                    steps.extend(self._extract_nested_steps(v))
        elif isinstance(obj, list):
            for item in obj:
                if isinstance(item, dict):
                    if any(k in item for k in ('action', 'observation', 'thought', 'response', 'query')):
                        steps.append(item)
                    else:
                        steps.extend(self._extract_nested_steps(item))
                elif isinstance(item, list):
                    steps.extend(self._extract_nested_steps(item))
        return steps

    def parse_file(self, file_path: Path) -> Tuple[List[Turn], Dict[str, Any]]:
        """Parse SWE-Agent format trajectory file."""
        with open(file_path, encoding='utf-8', errors='replace') as f:
            data = json.load(f)

        turns = []
        trajectory = data.get('trajectory', [])
        system_prompt, prompt = self._extract_prompt_info(data)
        turn_id = 0

        for turn_data in trajectory:
            nested_steps = self._extract_nested_steps(turn_data.get('response'))
            if nested_steps:
                if not prompt:
                    issue_desc = turn_data.get('issue_description', '')
                    if isinstance(issue_desc, str):
                        prompt = issue_desc
                prev_obs = ""
                for nested in nested_steps:
                    if not isinstance(nested, dict):
                        continue
                    action = nested.get('action', '')
                    thought = nested.get('thought', '')
                    observation = nested.get('observation', '')
                    response = nested.get('response', '')
                    turn_input = nested.get('query', nested.get('input', prev_obs))
                    if not response:
                        parts = []
                        if thought:
                            parts.append(str(thought))
                        if action:
                            parts.append(str(action))
                        response = '\n'.join(parts)

                    if not (action or thought or observation or response):
                        continue

                    turn = Turn(
                        turn_id=turn_id,
                        input=str(turn_input) if turn_input else '',
                        response=str(response) if response else '',
                        thought=str(thought) if thought else '',
                        action=str(action) if action else '',
                        observation=str(observation) if observation else '',
                        execution_time=float(nested.get('execution_time', 0.0) or 0.0),
                    )
                    turn.action_type = self.classifier.classify(turn.action)
                    turns.append(turn)
                    turn_id += 1
                    if observation:
                        prev_obs = str(observation)
                continue

            turn_input = turn_data.get('query', '')
            if isinstance(turn_input, str):
                pass
            elif isinstance(turn_input, (int, float)):
                turn_input = str(turn_input)
            else:
                turn_input = ''

            turn = Turn(
                turn_id=turn_id,
                input=turn_input,
                response=turn_data.get('response', ''),
                thought=turn_data.get('thought', ''),
                action=turn_data.get('action', ''),
                observation=turn_data.get('observation', ''),
                execution_time=turn_data.get('execution_time', 0.0),
            )
            turn.action_type = self.classifier.classify(turn.action)
            turns.append(turn)
            turn_id += 1

        info = data.get('info', {})
        return turns, {
            'format_type': self.format_type,
            'exit_status': info.get('exit_status', ''),
            'patch': info.get('submission', ''),
            'prompt': prompt,
            'system_prompt': system_prompt,
        }
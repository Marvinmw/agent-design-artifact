"""
Parser for GRU agent format trajectories.

Handles: 20240824_gru, 20241208_gru

Format: .json files with {environment, trajectory: {title, content, opts, details}}
details[0].exportedConversation.plans contains the agent steps (nested list).
Each step has: name, thought, args, observation, status.
"""

import json
from pathlib import Path
from typing import List, Dict, Any, Tuple

from .base import BaseParser, Turn, ActionType


# Map GRU tool names to classifiable action strings
_GRU_TOOL_MAP = {
    'searchSymbol': ('search', ActionType.EXPLORATION),
    'readFile': ('cat', ActionType.EXPLORATION),
    'runBash': (None, None),  # extract command from args
    'editFile': ('edit', ActionType.MODIFICATION),
    'writeFile': ('create', ActionType.MODIFICATION),
    'setFileChangePlan': ('edit plan', ActionType.MODIFICATION),
    'addInterestedFile': ('view', ActionType.EXPLORATION),
    'finish': ('submit', ActionType.UTILITY),
}


class GRUParser(BaseParser):
    """Parser for GRU agent trajectory format."""

    format_type = "gru"

    COMPATIBLE_MODELS = ['gru']

    def can_parse(self, file_path: Path, data: Any = None) -> bool:
        """Check if file is GRU format."""
        if file_path.suffix != '.json':
            return False

        if data is None:
            try:
                with open(file_path, encoding='utf-8', errors='replace') as f:
                    data = json.load(f)
            except (json.JSONDecodeError, IOError):
                return False

        # GRU has trajectory with details containing exportedConversation
        if not isinstance(data, dict):
            return False

        if 'trajectory' not in data:
            return False

        trajectory = data.get('trajectory', {})
        if not isinstance(trajectory, dict):
            return False

        details = trajectory.get('details', [])
        if not isinstance(details, list) or len(details) == 0:
            return False

        # Check for exportedConversation
        first_detail = details[0]
        if isinstance(first_detail, dict) and 'exportedConversation' in first_detail:
            return True

        return False

    def parse_file(self, file_path: Path) -> Tuple[List[Turn], Dict[str, Any]]:
        """Parse GRU format trajectory file."""
        with open(file_path, encoding='utf-8', errors='replace') as f:
            data = json.load(f)

        turns = []
        turn_id = 0

        trajectory = data.get('trajectory', {})
        details = trajectory.get('details', [])

        if not details:
            return turns, {'format_type': self.format_type, 'exit_status': '', 'patch': '',
                           'prompt': '', 'system_prompt': ''}

        exported = details[0].get('exportedConversation', {})

        # Extract prompt and system_prompt
        prompt = ''
        system_prompt = ''
        # GRU stores the issue/problem in trajectory content or environment
        env = data.get('environment', {})
        if isinstance(env, dict):
            prompt = env.get('issue', env.get('problem_statement', ''))
        if not prompt:
            prompt = trajectory.get('content', trajectory.get('title', ''))
        # Check exported conversation for system messages
        conv_messages = exported.get('messages', [])
        for msg in conv_messages:
            if isinstance(msg, dict) and msg.get('role') == 'system':
                system_prompt = msg.get('content', '')
                break

        # Parse plans (the real agent steps)
        prev_observation = prompt
        plans = exported.get('plans', [])
        for phase_group in plans:
            if not isinstance(phase_group, list):
                continue
            for phase in phase_group:
                steps = phase if isinstance(phase, list) else [phase]
                for step in steps:
                    if not isinstance(step, dict):
                        continue
                    turn = self._parse_step(step, turn_id, prev_observation)
                    if turn:
                        turns.append(turn)
                        prev_observation = turn.observation if turn.observation else prev_observation
                        turn_id += 1

        return turns, {
            'format_type': self.format_type,
            'exit_status': '',
            'patch': '',
            'prompt': prompt,
            'system_prompt': system_prompt,
        }

    def _parse_step(self, step: Dict, turn_id: int, prev_observation: str) -> Turn:
        """Parse a single GRU plan step into a Turn."""
        name = step.get('name', '')
        if not name or name == 'finish':
            return None

        thought = step.get('thought', '')
        observation = str(step.get('observation', ''))
        args = step.get('args', {})
        if not isinstance(args, dict):
            args = {}

        action, action_type = self._format_action(name, args)

        # GRU steps may have input (prompt) and raw response
        step_input = step.get('input', step.get('prompt', ''))
        step_response = step.get('response', step.get('result', ''))
        if not step_input:
            step_input = prev_observation
        if not step_response:
            step_response = thought
            if action:
                step_response = f"{step_response}\n{action}".strip() if step_response else action

        turn = Turn(
            turn_id=turn_id,
            input=str(step_input) if step_input else '',
            response=str(step_response) if step_response else '',
            thought=thought,
            action=action,
            observation=observation,
        )
        if action_type:
            turn.action_type = action_type
        else:
            turn.action_type = self.classifier.classify(action)
        return turn

    def _format_action(self, name: str, args: Dict) -> Tuple[str, ActionType]:
        """Convert GRU tool name + args to a classifiable action string."""
        path = args.get('filePath', args.get('path', ''))

        if name == 'runBash':
            cmd = args.get('command', args.get('script', ''))
            if cmd:
                return cmd, None  # let classifier handle bash
            return 'bash', ActionType.UTILITY

        if name in ('searchSymbol', 'searchFile', 'searchDirectory'):
            query = args.get('symbolName', args.get('query', args.get('pattern', '')))
            if query and path:
                return f"grep -r '{query}' {path}", ActionType.EXPLORATION
            elif query:
                return f"grep -r '{query}'", ActionType.EXPLORATION
            return f"search {path}" if path else 'search', ActionType.EXPLORATION

        if name == 'readFile':
            return f"cat {path}" if path else 'cat', ActionType.EXPLORATION

        if name in ('editFile', 'writeFile', 'setFileChangePlan'):
            return f"edit {path}" if path else 'edit', ActionType.MODIFICATION

        if name == 'addInterestedFile':
            return f"view {path}" if path else 'view', ActionType.EXPLORATION

        # Fallback
        mapped = _GRU_TOOL_MAP.get(name)
        if mapped:
            return (mapped[0] or name), mapped[1]
        return name, ActionType.UTILITY

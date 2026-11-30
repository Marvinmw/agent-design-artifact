"""
Parser for WandB Programmer agent format trajectories.

Handles: 20250117_wandb_programmer_o1_crosscheck5

Format: JSON files with testCommandTrajectory/solutionTrajectories structure.
"""

import json
from pathlib import Path
from typing import List, Dict, Any, Tuple

from .base import BaseParser, Turn, ActionType


class WandBParser(BaseParser):
    """Parser for WandB Programmer agent trajectory format."""

    format_type = "wandb"

    COMPATIBLE_MODELS = ['wandb_programmer']

    def can_parse(self, file_path: Path, data: Any = None) -> bool:
        if file_path.suffix != '.json':
            return False

        if data is None:
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
            except (json.JSONDecodeError, IOError):
                return False

        if isinstance(data, dict):
            return 'solutionTrajectories' in data or 'testCommandTrajectory' in data
        return False

    def parse_file(self, file_path: Path) -> Tuple[List[Turn], Dict[str, Any]]:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        turns = []
        turn_id = 0

        prompt_text = data.get('problem_statement', data.get('prompt', ''))
        system_prompt = data.get('system_prompt', data.get('systemPrompt', ''))
        if isinstance(prompt_text, dict):
            prompt_text = str(prompt_text)
        if isinstance(system_prompt, dict):
            system_prompt = str(system_prompt)

        solution_trajs = data.get('solutionTrajectories', {})

        inferred_prompt, inferred_system = self._infer_prompt_system(data)
        if not prompt_text:
            prompt_text = inferred_prompt
        if not system_prompt:
            system_prompt = inferred_system

        if isinstance(solution_trajs, dict):
            for key, traj in solution_trajs.items():
                turns.extend(self._parse_trajectory(traj, turn_id, prompt_text))
                turn_id = len(turns)
        elif isinstance(solution_trajs, list):
            for traj in solution_trajs:
                turns.extend(self._parse_trajectory(traj, turn_id, prompt_text))
                turn_id = len(turns)

        test_traj = data.get('testCommandTrajectory', [])
        if test_traj:
            turns.extend(self._parse_trajectory(test_traj, turn_id, prompt_text))

        return turns, {
            'format_type': self.format_type,
            'exit_status': '',
            'patch': '',
            'prompt': prompt_text if isinstance(prompt_text, str) else str(prompt_text),
            'system_prompt': system_prompt if isinstance(system_prompt, str) else str(system_prompt),
        }

    def _infer_prompt_system(self, data: Dict[str, Any]) -> Tuple[str, str]:
        prompt = ''
        system_prompt = ''

        def scan_messages(msgs: Any) -> None:
            nonlocal prompt, system_prompt
            if not isinstance(msgs, list):
                return
            for msg in msgs:
                if not isinstance(msg, dict):
                    continue
                role = msg.get('role', '')
                content = msg.get('content', '')
                content_text = content if isinstance(content, str) else json.dumps(content)
                if role == 'system' and content_text and not system_prompt:
                    system_prompt = content_text
                elif role == 'user' and content_text and not prompt:
                    prompt = content_text
                else:
                    # Only infer prompt/system from the leading message preamble.
                    # A later user/tool message is part of the trajectory, not the global task prompt.
                    return
                if prompt and system_prompt:
                    return

        scan_messages(data.get('testCommandTrajectory', []))
        if prompt and system_prompt:
            return prompt, system_prompt

        solution_trajs = data.get('solutionTrajectories', {})
        if isinstance(solution_trajs, dict):
            for traj in solution_trajs.values():
                scan_messages(traj)
                if prompt and system_prompt:
                    break
        elif isinstance(solution_trajs, list):
            for traj in solution_trajs:
                scan_messages(traj)
                if prompt and system_prompt:
                    break

        return prompt, system_prompt

    def _parse_trajectory(self, traj: Any, start_id: int, default_input: str = "") -> List[Turn]:
        turns = []
        turn_id = start_id

        if isinstance(traj, list):
            if traj and all(isinstance(entry, dict) and 'role' in entry for entry in traj):
                return self._parse_message_trajectory(traj, start_id, default_input)
            for entry in traj:
                if isinstance(entry, dict):
                    # Attach the prompt to the first turn of this trajectory.
                    is_first = (turn_id == start_id)
                    turn = self._parse_entry(entry, turn_id, default_input, is_first_turn=is_first)
                    if turn:
                        turns.append(turn)
                        turn_id += 1
                elif isinstance(entry, str):
                    if entry.strip():
                        turn = Turn(
                            turn_id=turn_id,
                            input=default_input if turn_id == start_id else "",
                            thought='',
                            action=entry.strip(),
                            observation='',
                        )
                        turn.action_type = self.classifier.classify(entry)
                        turns.append(turn)
                        turn_id += 1

        elif isinstance(traj, dict):
            if 'command' in traj or 'action' in traj:
                turn = self._parse_entry(traj, turn_id, default_input, is_first_turn=True)
                if turn:
                    turns.append(turn)
            else:
                for key, value in traj.items():
                    if isinstance(value, (list, dict)):
                        turns.extend(self._parse_trajectory(value, len(turns) + start_id, default_input))

        return turns

    def _parse_message_trajectory(self, messages: List[Dict[str, Any]], start_id: int, default_input: str = "") -> List[Turn]:
        turns = []
        turn_id = start_id

        pending_input = default_input if (turn_id == start_id and isinstance(default_input, str)) else ""

        for entry in messages:
            if not isinstance(entry, dict):
                continue

            role = entry.get('role', '')
            content = entry.get('content', '')
            content_text = content if isinstance(content, str) else json.dumps(content)

            if role == 'user':
                pending_input = content_text if content_text else pending_input

            elif role == 'tool':
                if turns and not turns[-1].observation:
                    turns[-1].observation = content_text
                elif turns and turns[-1].observation:
                    turns[-1].observation += '\n' + content_text
                continue

            elif role == 'system':
                continue

            elif role == 'assistant':
                action = self._extract_tool_action(entry)
                if not action:
                    continue

                raw_response = json.dumps(entry) if entry else ''
                turn = Turn(
                    turn_id=turn_id,
                    input=pending_input,
                    response=raw_response,
                    thought=content_text,
                    action=action,
                    observation='',
                )
                turn.action_type = self.classifier.classify(action)
                turns.append(turn)
                turn_id += 1

                pending_input = ""

        return turns

    def _extract_tool_action(self, entry: Dict[str, Any]) -> str:
        tool_calls = entry.get('tool_calls', [])
        if not isinstance(tool_calls, list):
            return ''

        for tc in tool_calls:
            if not isinstance(tc, dict):
                continue
            func = tc.get('function', {})
            if not isinstance(func, dict):
                continue
            func_name = func.get('name', '')
            func_args = func.get('arguments', '')

            if func_name == 'run_command':
                try:
                    args_dict = json.loads(func_args) if isinstance(func_args, str) else func_args
                except (json.JSONDecodeError, TypeError, ValueError):
                    args_dict = {}
                if isinstance(args_dict, dict):
                    command = args_dict.get('command', '')
                    if command:
                        return str(command)

            if func_args:
                return f"{func_name} {func_args}"
            if func_name:
                return func_name

        return ''

    def _parse_entry(self, entry: Dict, turn_id: int, default_input: str = "", is_first_turn: bool = False) -> Turn:
        action = entry.get('command', entry.get('action', ''))
        thought = entry.get('thought', entry.get('reasoning', entry.get('content', '')))
        observation = entry.get('output', entry.get('observation', entry.get('result', '')))

        if not action and 'tool_calls' in entry:
            tool_calls = entry.get('tool_calls', [])
            if tool_calls and isinstance(tool_calls, list):
                for tc in tool_calls:
                    if isinstance(tc, dict) and 'function' in tc:
                        func = tc['function']
                        func_name = func.get('name', '')
                        func_args = func.get('arguments', '')

                        if func_name == 'run_command':
                            try:
                                args_dict = json.loads(func_args) if isinstance(func_args, str) else func_args
                                action = args_dict.get('command', func_args)
                            except (json.JSONDecodeError, TypeError, ValueError):
                                action = func_args if func_args else func_name
                        else:
                            action = f"{func_name} {func_args}" if func_args else func_name
                        break

        if not action:
            return None

        raw_response = json.dumps(entry) if entry else ''

        turn = Turn(
            turn_id=turn_id,
            input=default_input if is_first_turn else "",
            response=raw_response,
            thought=thought if thought else '',
            action=action if action else '',
            observation=str(observation) if observation else '',
        )
        turn.action_type = self.classifier.classify(action)
        return turn

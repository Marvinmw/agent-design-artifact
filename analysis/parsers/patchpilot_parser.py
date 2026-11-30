"""
Parser for PatchPilot agent format trajectories.

Handles: 20250503_patchpilot-v1.1-o4-mini, 20250528_patchpilot_Co-PatcheR

Format: Nested directory structure with repair_log, reproduce_logs, and numbered JSON files.
"""

import json
import re
from pathlib import Path
from typing import List, Dict, Any, Tuple
import yaml

from .base import BaseParser, Turn, ActionType


class PatchPilotParser(BaseParser):
    """Parser for PatchPilot trajectory format."""

    format_type = "patchpilot"

    COMPATIBLE_MODELS = ['patchpilot', 'Co-PatcheR']

    def can_parse(self, file_path: Path, data: Any = None) -> bool:
        """Check if directory contains PatchPilot format."""
        if not file_path.is_dir():
            return False

        # Co-PatcheR stage roots (`localization`, `repair`, `reproduce`) are aggregate stores,
        # not per-instance trajectory directories.
        if file_path.name in {'localization', 'repair', 'reproduce', 'merged'}:
            return False

        # Cortexa / multistage instance dirs are composed of numbered JSON files and should be
        # handled by MultiStageParser instead of PatchPilotParser.
        numbered_json = list(file_path.glob('[0-9]_*.json')) + list(file_path.glob('[0-9][0-9]_*.json'))
        if len(numbered_json) >= 2:
            return False

        # Look for patchpilot-specific markers
        has_repair_log = (file_path / 'repair_log').exists() or any(file_path.glob('**/repair_log'))
        has_reproduce_logs = (file_path / 'reproduce_logs').exists() or any(file_path.glob('**/reproduce_logs'))
        has_copatcher = 'Co-PatcheR' in str(file_path) or 'copatcher' in str(file_path).lower()

        # Also check for structured stage files.
        json_files = list(file_path.glob('*.json'))
        yaml_files = list(file_path.glob('*.yaml')) + list(file_path.glob('*.yml'))
        patchpilot_stages = ['localization', 'repair', 'verification', 'reproduce']
        has_stage_files = any(
            any(stage in f.name.lower() for stage in patchpilot_stages)
            for f in json_files
        )

        has_editing_yaml = any(f.name.lower().startswith('editing-') for f in yaml_files)

        return has_repair_log or has_reproduce_logs or has_stage_files or has_editing_yaml

    def parse_directory(self, dir_path: Path) -> Tuple[List[Turn], Dict[str, Any]]:
        """Parse PatchPilot directory structure."""
        turns = []
        turn_id = 0
        patch = ""

        # Parse repair_log if exists
        repair_log_dir = dir_path / 'repair_log'
        if repair_log_dir.exists():
            repair_turns = self._parse_repair_log(repair_log_dir, turn_id)
            turns.extend(repair_turns)
            turn_id += len(repair_turns)

        # Parse reproduce_logs if exists
        reproduce_dir = dir_path / 'reproduce_logs'
        if reproduce_dir.exists():
            repro_turns = self._parse_reproduce_logs(reproduce_dir, turn_id)
            turns.extend(repro_turns)
            turn_id += len(repro_turns)

        # Parse numbered JSON files
        json_files = list(dir_path.glob('*.json'))
        numbered_files = [(f, int(re.match(r'^(\d+)', f.name).group(1)))
                         for f in json_files if re.match(r'^\d+', f.name)]
        numbered_files.sort(key=lambda x: x[1])

        for file_path, _ in numbered_files:
            new_turns = self._parse_stage_file(file_path, turn_id)
            turns.extend(new_turns)
            turn_id += len(new_turns)

        # Parse editing YAML files used by IBM-SWE / PatchPilot variants.
        for yaml_file in sorted(list(dir_path.glob('Editing-*.yaml')) + list(dir_path.glob('Editing-*.yml'))):
            new_turns, yaml_patch = self._parse_editing_yaml(yaml_file, turn_id)
            turns.extend(new_turns)
            turn_id += len(new_turns)
            if yaml_patch and not patch:
                patch = yaml_patch

        # Look for patch file
        for patch_file in dir_path.glob('*.patch'):
            try:
                with open(patch_file, 'r', encoding='utf-8') as f:
                    patch = f.read()
                break
            except (IOError, UnicodeDecodeError):
                pass

        # Also check for patch in model_patch.txt or similar
        if not patch:
            for name in ['model_patch.txt', 'patch.diff', 'final_patch.txt']:
                patch_file = dir_path / name
                if patch_file.exists():
                    try:
                        with open(patch_file, 'r', encoding='utf-8') as f:
                            patch = f.read()
                        break
                    except (IOError, UnicodeDecodeError):
                        pass

        return turns, {
            'format_type': self.format_type,
            'exit_status': '',
            'patch': patch,
            'prompt': '',
            'system_prompt': '',
        }

    def _parse_editing_yaml(self, file_path: Path, start_id: int) -> Tuple[List[Turn], str]:
        """Parse IBM-SWE/PatchPilot YAML editing trajectories."""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = yaml.safe_load(f) or {}
        except Exception:
            return [], ''

        trajectory = data.get('trajectory')
        if not isinstance(trajectory, list):
            return [], str(data.get('git_patch', '') or '')

        turns = []
        turn_id = start_id
        prompt = ''
        last_user = ''
        file_path_hint = str(data.get('file_path', '') or '')

        for msg in trajectory:
            if not isinstance(msg, dict):
                continue

            role = msg.get('role', '')
            content = str(msg.get('content', '') or '')

            if role == 'user':
                last_user = content
                if not prompt:
                    prompt = content
                continue

            if role != 'assistant' or not content:
                continue

            action = ''
            if '<|search_start|>' in content and '<|replace_start|>' in content:
                action = f"edit {file_path_hint}".strip() if file_path_hint else 'edit'
            elif '```' in content:
                thought, extracted = self._extract_thought_action(content)
                action = extracted or ''

            if not action:
                continue

            turn = Turn(
                turn_id=turn_id,
                input=last_user if last_user else prompt,
                response=content,
                thought='',
                action=action,
                observation='',
            )
            turn.action_type = self.classifier.classify(turn.action)
            turns.append(turn)
            turn_id += 1

        return turns, str(data.get('git_patch', '') or '')

    def _parse_repair_log(self, log_dir: Path, start_id: int) -> List[Turn]:
        """Parse repair_log directory."""
        turns = []
        turn_id = start_id

        for log_file in sorted(log_dir.iterdir()):
            if log_file.is_file():
                new_turns = self._parse_log_file(log_file, turn_id)
                turns.extend(new_turns)
                turn_id += len(new_turns)

        return turns

    def _parse_reproduce_logs(self, log_dir: Path, start_id: int) -> List[Turn]:
        """Parse reproduce_logs directory."""
        turns = []
        turn_id = start_id

        for log_file in sorted(log_dir.iterdir()):
            if log_file.is_file():
                new_turns = self._parse_log_file(log_file, turn_id, is_test=True)
                turns.extend(new_turns)
                turn_id += len(new_turns)

        return turns

    def _parse_log_file(self, log_file: Path, start_id: int, is_test: bool = False) -> List[Turn]:
        """Parse a log file."""
        turns = []
        turn_id = start_id

        try:
            with open(log_file, 'r', encoding='utf-8') as f:
                content = f.read()
        except (IOError, UnicodeDecodeError):
            return turns

        # Try to parse as JSON first
        try:
            data = json.loads(content)
            return self._parse_json_log(data, turn_id, is_test)
        except json.JSONDecodeError:
            pass

        # Parse as text log
        # Look for action patterns
        patterns = [
            (r'Command:\s*(.+?)(?:\n|$)', ActionType.UTILITY),
            (r'Running:\s*(.+?)(?:\n|$)', ActionType.UTILITY),
            (r'Test:\s*(.+?)(?:\n|$)', ActionType.TEST),
            (r'Edit file:\s*(.+?)(?:\n|$)', ActionType.MODIFICATION),
            (r'Search:\s*(.+?)(?:\n|$)', ActionType.EXPLORATION),
        ]

        for pattern, action_type in patterns:
            matches = re.findall(pattern, content, re.MULTILINE)
            for match in matches:
                action = match.strip()
                if action:
                    turn = Turn(
                        turn_id=turn_id,
                        thought='',
                        action=action,
                        observation='',
                    )
                    turn.action_type = action_type if not is_test else ActionType.TEST
                    turns.append(turn)
                    turn_id += 1

        return turns

    def _parse_json_log(self, data: Any, start_id: int, is_test: bool = False) -> List[Turn]:
        """Parse JSON log data."""
        turns = []
        turn_id = start_id

        if isinstance(data, dict):
            # Look for actions, commands, etc.
            for key in ['actions', 'commands', 'steps', 'trajectory']:
                if key in data and isinstance(data[key], list):
                    for item in data[key]:
                        turn = self._parse_item(item, turn_id, is_test)
                        if turn:
                            turns.append(turn)
                            turn_id += 1

            # Also parse direct action/command fields
            if 'action' in data or 'command' in data:
                turn = self._parse_item(data, turn_id, is_test)
                if turn:
                    turns.append(turn)

        elif isinstance(data, list):
            for item in data:
                turn = self._parse_item(item, turn_id, is_test)
                if turn:
                    turns.append(turn)
                    turn_id += 1

        return turns

    def _parse_item(self, item: Any, turn_id: int, is_test: bool = False) -> Turn:
        """Parse a single item."""
        if not isinstance(item, dict):
            if isinstance(item, str) and item.strip():
                turn = Turn(
                    turn_id=turn_id,
                    thought='',
                    action=item,
                    observation='',
                )
                turn.action_type = ActionType.TEST if is_test else self.classifier.classify(item)
                return turn
            return None

        action = item.get('action', item.get('command', item.get('content', '')))
        thought = item.get('thought', item.get('reasoning', ''))
        observation = item.get('observation', item.get('output', item.get('result', '')))
        step_input = item.get('input', item.get('prompt', ''))
        step_response = item.get('response', '')

        if not action:
            return None

        turn = Turn(
            turn_id=turn_id,
            input=str(step_input) if step_input else '',
            response=str(step_response) if step_response else '',
            thought=str(thought) if thought else '',
            action=str(action),
            observation=str(observation) if observation else '',
        )
        turn.action_type = ActionType.TEST if is_test else self.classifier.classify(str(action))
        return turn

    def _parse_stage_file(self, file_path: Path, start_id: int) -> List[Turn]:
        """Parse a numbered stage JSON file."""
        turns = []
        turn_id = start_id

        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
        except (json.JSONDecodeError, IOError):
            return turns

        # Determine stage from filename
        stage_name = re.sub(r'^\d+_?', '', file_path.stem).lower()

        if not isinstance(data, dict):
            return turns

        # Extract prompt/response from stage data for input/response fields
        stage_input = data.get('prompt', data.get('input', ''))
        stage_response = data.get('response', data.get('output', ''))

        # Common stage patterns
        if 'localization' in stage_name:
            # Localization stage - exploration
            files = data.get('files', data.get('located_files', []))
            if files:
                turn = Turn(
                    turn_id=turn_id,
                    input=str(stage_input) if stage_input else '',
                    response=str(stage_response) if stage_response else '',
                    thought=data.get('reasoning', ''),
                    action=f"localize {len(files)} files",
                    observation=str(files),
                    agent_phase='localization',
                )
                turn.action_type = ActionType.EXPLORATION
                turns.append(turn)
                turn_id += 1

        elif 'repair' in stage_name or 'patch' in stage_name:
            # Repair stage - modification
            turn = Turn(
                turn_id=turn_id,
                input=str(stage_input) if stage_input else '',
                response=str(stage_response) if stage_response else '',
                thought=data.get('reasoning', data.get('thought', '')),
                action='generate patch',
                observation=data.get('patch', data.get('output', '')),
                agent_phase='repair',
            )
            turn.action_type = ActionType.MODIFICATION
            turns.append(turn)
            turn_id += 1

        elif 'verification' in stage_name or 'test' in stage_name or 'reproduce' in stage_name:
            # Verification stage - test
            turn = Turn(
                turn_id=turn_id,
                input=str(stage_input) if stage_input else '',
                response=str(stage_response) if stage_response else '',
                thought=data.get('reasoning', ''),
                action='run tests',
                observation=data.get('result', data.get('output', '')),
                agent_phase='verification',
            )
            turn.action_type = ActionType.TEST
            turns.append(turn)
            turn_id += 1

        else:
            # Generic stage
            turn = Turn(
                turn_id=turn_id,
                input=str(stage_input) if stage_input else '',
                response=str(stage_response) if stage_response else '',
                thought=data.get('reasoning', data.get('prompt', '')),
                action=stage_name or 'analyze',
                observation=data.get('response', data.get('output', '')),
                agent_phase=stage_name,
            )
            turn.action_type = self.classifier.classify(stage_name)
            turns.append(turn)

        return turns

    def parse_file(self, file_path: Path) -> Tuple[List[Turn], Dict[str, Any]]:
        """Parse file - delegates to parse_directory."""
        if file_path.is_dir():
            return self.parse_directory(file_path)
        return [], {'format_type': self.format_type, 'prompt': '', 'system_prompt': ''}

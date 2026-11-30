"""
Parser for SWE-Fixer agent format trajectories.

Handles: 20241128_SWE-Fixer

Format: JSON Lines files (edit_trajs.jsonl, retrieval_trajs.json) with instance data.
"""

import json
import re
from pathlib import Path
from typing import List, Dict, Any, Tuple

from .base import BaseParser, Turn, ActionType


class SWEFixerParser(BaseParser):
    """Parser for SWE-Fixer trajectory format."""

    format_type = "swefixer"

    COMPATIBLE_MODELS = ['SWE-Fixer']

    def can_parse(self, file_path: Path, data: Any = None) -> bool:
        """Check if file is SWE-Fixer format."""
        # Handle directory
        if file_path.is_dir():
            # Look for edit_trajs.jsonl or retrieval_trajs.json
            has_edit_trajs = (file_path / 'edit_trajs.jsonl').exists()
            has_retrieval = (file_path / 'retrieval_trajs.json').exists()
            return has_edit_trajs or has_retrieval

        # Handle .jsonl file
        if file_path.suffix == '.jsonl':
            return any(name in file_path.name for name in ('edit_trajs', 'retrieval', 'verified_trajs'))

        return False

    def parse_directory(self, dir_path: Path) -> Tuple[List[Turn], Dict[str, Any]]:
        """Parse SWE-Fixer directory structure."""
        turns = []
        turn_id = 0
        patch = ""

        # Try edit_trajs.jsonl first (main trajectories)
        edit_trajs_file = dir_path / 'edit_trajs.jsonl'
        if edit_trajs_file.exists():
            new_turns = self._parse_jsonl_file(edit_trajs_file, turn_id)
            turns.extend(new_turns)
            turn_id += len(new_turns)

        # Also parse retrieval_trajs.json for exploration actions
        retrieval_file = dir_path / 'retrieval_trajs.json'
        if retrieval_file.exists():
            new_turns = self._parse_retrieval_file(retrieval_file, turn_id)
            turns.extend(new_turns)
            turn_id += len(new_turns)

        return turns, {
            'format_type': self.format_type,
            'exit_status': '',
            'patch': patch,
            'prompt': '',
            'system_prompt': '',
        }

    def parse_file(self, file_path: Path) -> Tuple[List[Turn], Dict[str, Any]]:
        """Parse SWE-Fixer file."""
        if file_path.is_dir():
            return self.parse_directory(file_path)

        if file_path.suffix == '.jsonl':
            if 'verified_trajs' in file_path.name:
                return [], {
                    'format_type': self.format_type,
                    'instances': self._parse_verified_instances(file_path),
                    'exit_status': '',
                    'patch': '',
                    'prompt': '',
                    'system_prompt': '',
                }
            if 'edit_trajs' in file_path.name:
                return [], {
                    'format_type': self.format_type,
                    'instances': self._parse_edit_prediction_instances(file_path),
                    'exit_status': '',
                    'patch': '',
                    'prompt': '',
                    'system_prompt': '',
                }
            turns = self._parse_jsonl_file(file_path, 0)
            return turns, {
                'format_type': self.format_type,
                'exit_status': '',
                'patch': '',
                'prompt': '',
                'system_prompt': '',
            }

        return [], {'format_type': self.format_type, 'prompt': '', 'system_prompt': ''}

    def _load_retrieval_data(self, file_path: Path) -> Dict[str, Dict]:
        """Load per-instance retrieval data from retrieval_trajs.json in the same directory."""
        retrieval_map = {}
        retrieval_file = file_path.parent / 'retrieval_trajs.json'
        if not retrieval_file.exists():
            return retrieval_map
        try:
            with open(retrieval_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            results = data.get('results', [])
            if isinstance(results, list):
                for r in results:
                    iid = r.get('instance_id')
                    if iid:
                        retrieval_map[iid] = r
        except (json.JSONDecodeError, IOError):
            pass
        return retrieval_map

    def _make_retrieval_turn(self, retrieval_entry: Dict, turn_id: int) -> Turn:
        """Create a retrieval turn from retrieval data."""
        prediction = retrieval_entry.get('prediction', '')
        retrieval_files = retrieval_entry.get('retrieval_files', [])
        if isinstance(prediction, str):
            try:
                pred_data = json.loads(prediction)
                files = pred_data.get('files for editing', [])
            except (json.JSONDecodeError, TypeError):
                files = []
        else:
            files = []

        obs = f"Retrieved {len(retrieval_files)} files" if retrieval_files else (
            f"Predicted {len(files)} files for editing" if files else "Retrieved code context"
        )

        turn = Turn(
            turn_id=turn_id,
            thought="Locating relevant files via retrieval model",
            action="retrieve_files",
            observation=obs,
        )
        turn.action_type = ActionType.EXPLORATION
        return turn

    def _parse_edit_prediction_instances(self, file_path: Path) -> List[Dict[str, Any]]:
        """Parse older edit_trajs.jsonl prediction dumps into per-instance records."""
        instances = []
        retrieval_map = self._load_retrieval_data(file_path)

        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        entry = json.loads(line)
                    except json.JSONDecodeError:
                        continue

                    instance_id = entry.get('instance_id')
                    if not instance_id:
                        continue

                    turns = []
                    tid = 0

                    # Add retrieval turn if data available
                    if instance_id in retrieval_map:
                        turns.append(self._make_retrieval_turn(retrieval_map[instance_id], tid))
                        tid += 1

                    prediction = entry.get('prediction', '')
                    thought = ''
                    if isinstance(prediction, str):
                        thought = prediction[:5000]

                    edit_turn = Turn(
                        turn_id=tid,
                        thought=thought,
                        action='generate_patch',
                        observation='',
                    )
                    edit_turn.action_type = ActionType.MODIFICATION
                    turns.append(edit_turn)

                    instances.append({
                        'instance_id': instance_id,
                        'turns': turns,
                        'patch': entry.get('model_patch', entry.get('git_diffs', '')),
                        'prompt': '',
                        'system_prompt': '',
                        'exit_status': '',
                    })
        except IOError:
            pass

        return instances

    def _parse_verified_instances(self, file_path: Path) -> List[Dict[str, Any]]:
        """Parse aggregate verified_trajs.jsonl into per-instance records."""
        instances = []
        retrieval_map = self._load_retrieval_data(file_path)

        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        entry = json.loads(line)
                    except json.JSONDecodeError:
                        continue

                    instance_id = entry.get('instance_id')
                    if not instance_id:
                        continue

                    turns = []
                    tid = 0

                    # Add retrieval turn if data available
                    if instance_id in retrieval_map:
                        turns.append(self._make_retrieval_turn(retrieval_map[instance_id], tid))
                        tid += 1

                    patch = entry.get('model_patch', '')
                    reasoning = entry.get('model_reasoning', '')
                    edit_turn = Turn(
                        turn_id=tid,
                        thought=str(reasoning)[:5000] if reasoning else '',
                        action='generate_patch',
                        observation='',
                    )
                    edit_turn.action_type = ActionType.MODIFICATION
                    turns.append(edit_turn)

                    instances.append({
                        'instance_id': instance_id,
                        'turns': turns,
                        'patch': patch,
                        'prompt': '',
                        'system_prompt': '',
                        'exit_status': '',
                    })
        except IOError:
            pass

        return instances

    def _parse_jsonl_file(self, file_path: Path, start_id: int) -> List[Turn]:
        """Parse JSONL file with trajectory data."""
        turns = []
        turn_id = start_id

        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        entry = json.loads(line)
                        new_turns = self._parse_entry(entry, turn_id)
                        turns.extend(new_turns)
                        turn_id += len(new_turns)
                    except json.JSONDecodeError:
                        continue
        except IOError:
            pass

        return turns

    def _parse_retrieval_file(self, file_path: Path, start_id: int) -> List[Turn]:
        """Parse retrieval trajectories JSON file."""
        turns = []
        turn_id = start_id

        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)

            if isinstance(data, dict):
                # Format: {instance_id: retrieval_data}
                for instance_id, retrieval_data in data.items():
                    new_turns = self._parse_retrieval_entry(retrieval_data, turn_id)
                    turns.extend(new_turns)
                    turn_id += len(new_turns)
            elif isinstance(data, list):
                for entry in data:
                    new_turns = self._parse_retrieval_entry(entry, turn_id)
                    turns.extend(new_turns)
                    turn_id += len(new_turns)

        except (json.JSONDecodeError, IOError):
            pass

        return turns

    def _parse_entry(self, entry: Dict, start_id: int) -> List[Turn]:
        """Parse a single JSONL entry."""
        turns = []
        turn_id = start_id

        if not isinstance(entry, dict):
            return turns

        # Check for trajectory/history fields
        trajectory = entry.get('trajectory', entry.get('history', entry.get('messages', [])))

        if isinstance(trajectory, list):
            for item in trajectory:
                if isinstance(item, dict):
                    turn = self._parse_turn_item(item, turn_id)
                    if turn:
                        turns.append(turn)
                        turn_id += 1
                elif isinstance(item, str):
                    # Simple string action
                    if item.strip():
                        turn = Turn(
                            turn_id=turn_id,
                            thought='',
                            action=item,
                            observation='',
                        )
                        turn.action_type = self.classifier.classify(item)
                        turns.append(turn)
                        turn_id += 1

        # Also check for edit/patch data
        edits = entry.get('edits', entry.get('patches', []))
        if isinstance(edits, list):
            for edit in edits:
                if isinstance(edit, dict):
                    file_path = edit.get('file', edit.get('path', ''))
                    action = f"edit {file_path}" if file_path else "edit file"
                    turn = Turn(
                        turn_id=turn_id,
                        thought=edit.get('reasoning', ''),
                        action=action,
                        observation='',
                    )
                    turn.action_type = ActionType.MODIFICATION
                    turns.append(turn)
                    turn_id += 1

        return turns

    def _parse_turn_item(self, item: Dict, turn_id: int) -> Turn:
        """Parse a single turn item."""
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
        turn.action_type = self.classifier.classify(str(action))
        return turn

    def _parse_retrieval_entry(self, entry: Any, start_id: int) -> List[Turn]:
        """Parse a retrieval entry."""
        turns = []
        turn_id = start_id

        if isinstance(entry, dict):
            # Look for searched files, queries, etc.
            files = entry.get('files', entry.get('retrieved_files', []))
            query = entry.get('query', entry.get('search_query', ''))

            if query:
                turn = Turn(
                    turn_id=turn_id,
                    thought=str(query),
                    action='search files',
                    observation='',
                )
                turn.action_type = ActionType.EXPLORATION
                turns.append(turn)
                turn_id += 1

            if isinstance(files, list):
                for f in files[:5]:  # Limit to first 5 files
                    file_path = f.get('path', f) if isinstance(f, dict) else str(f)
                    turn = Turn(
                        turn_id=turn_id,
                        thought='',
                        action=f"view {file_path}",
                        observation='',
                    )
                    turn.action_type = ActionType.EXPLORATION
                    turns.append(turn)
                    turn_id += 1

        return turns

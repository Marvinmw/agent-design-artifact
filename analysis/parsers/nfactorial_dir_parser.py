"""
Parser for nfactorial directory-based format trajectories.

Handles: 20241030_nfactorial, 20241105_nfactorial

Format: Subdirectories with sample_N.logs, locations.logs, scorer.logs, patch.diff files.
"""

import re
from pathlib import Path
from typing import List, Dict, Any, Tuple

from .base import BaseParser, Turn, ActionType


class NFactorialDirParser(BaseParser):
    """Parser for nfactorial directory-based trajectory format."""

    format_type = "nfactorial_dir"

    COMPATIBLE_MODELS = ['nfactorial']

    def can_parse(self, file_path: Path, data: Any = None) -> bool:
        """Check if directory contains nfactorial format."""
        if not file_path.is_dir():
            return False

        # Look for sample_N.logs or sample_new_N.logs files
        sample_files = list(file_path.glob('sample_*.logs'))
        sample_new_files = list(file_path.glob('sample_new_*.logs'))
        has_locations = (file_path / 'locations.logs').exists()
        has_scorer = (file_path / 'scorer.logs').exists()

        return len(sample_files) > 0 or len(sample_new_files) > 0 or (has_locations and has_scorer)

    def parse_directory(self, dir_path: Path) -> Tuple[List[Turn], Dict[str, Any]]:
        """Parse nfactorial directory format."""
        turns = []
        turn_id = 0

        # Parse sample files in order (both sample_N.logs and sample_new_N.logs)
        sample_files = sorted(list(dir_path.glob('sample_*.logs')) + list(dir_path.glob('sample_new_*.logs')))

        for sample_file in sample_files:
            sample_turns = self._parse_log_file(sample_file, turn_id)
            turns.extend(sample_turns)
            turn_id += len(sample_turns)

        # Also parse locations.logs for exploration actions
        locations_file = dir_path / 'locations.logs'
        if locations_file.exists():
            loc_turns = self._parse_locations_file(locations_file, turn_id)
            turns.extend(loc_turns)
            turn_id += len(loc_turns)

        # Extract patch if available
        patch = ""
        patch_file = dir_path / 'patch.diff'
        if patch_file.exists():
            try:
                with open(patch_file, 'r', encoding='utf-8') as f:
                    patch = f.read()
            except (IOError, UnicodeDecodeError):
                pass

        # Extract prompt from scorer.logs if available
        prompt = ""
        system_prompt = ""
        scorer_file = dir_path / 'scorer.logs'
        if scorer_file.exists():
            try:
                with open(scorer_file, 'r', encoding='utf-8') as f:
                    scorer_content = f.read()
                # Remove ANSI codes
                scorer_content = re.sub(r'\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])', '', scorer_content)
                scorer_content = re.sub(r'\[\d+m', '', scorer_content)
                # Look for prompt/instruction patterns
                prompt_match = re.search(r'INFO - (?:Prompt|Task|Issue)[:\s]+(.+?)(?=\n\d{4}-\d{2}-\d{2}|\Z)', scorer_content, re.DOTALL)
                if prompt_match:
                    prompt = prompt_match.group(1).strip()
            except (IOError, UnicodeDecodeError):
                pass

        return turns, {
            'format_type': self.format_type,
            'exit_status': '',
            'patch': patch,
            'prompt': prompt,
            'system_prompt': system_prompt,
        }

    def _parse_log_file(self, file_path: Path, start_id: int) -> List[Turn]:
        """Parse a sample log file."""
        turns = []
        turn_id = start_id

        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
        except (IOError, UnicodeDecodeError):
            return turns

        # Remove ANSI codes
        content = re.sub(r'\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])', '', content)
        content = re.sub(r'\[\d+m', '', content)

        # Look for change plan sections
        plan_pattern = r'INFO - Change plan:(.*?)(?=\d{4}-\d{2}-\d{2}|\Z)'
        plans = re.findall(plan_pattern, content, re.DOTALL)

        for plan in plans:
            # Create a turn for each plan
            plan_text = plan.strip()

            turn = Turn(
                turn_id=turn_id,
                response=plan_text,
                thought=plan_text,
                action='propose change plan',
                observation='',
            )
            turn.action_type = ActionType.MODIFICATION
            turns.append(turn)
            turn_id += 1

        # Look for file edits
        edit_pattern = r'INFO - (?:Editing|Modifying|Updating) file[:\s]+([^\n]+)'
        edits = re.findall(edit_pattern, content)

        for edit in edits:
            turn = Turn(
                turn_id=turn_id,
                thought='',
                action=f"edit {edit.strip()}",
                observation='',
            )
            turn.action_type = ActionType.MODIFICATION
            turns.append(turn)
            turn_id += 1

        # Newer nfactorial logs use explicit THOUGHT / Executing script blocks.
        exec_matches = list(re.finditer(r'INFO - Executing script\s*\n(.*?)(?=\n\d{4}-\d{2}-\d{2} - |\Z)', content, re.DOTALL))
        for match in exec_matches:
            action = match.group(1).strip()
            if not action:
                continue
            turn = Turn(
                turn_id=turn_id,
                action=action,
                observation='',
            )
            turn.action_type = self.classifier.classify(action)
            turns.append(turn)
            turn_id += 1

        create_matches = list(re.finditer(r'INFO - Create a new file\s*\n([^\n]+)', content))
        for match in create_matches:
            path = match.group(1).strip()
            if not path:
                continue
            turn = Turn(
                turn_id=turn_id,
                action=f'create {path}',
                observation='',
            )
            turn.action_type = ActionType.MODIFICATION
            turns.append(turn)
            turn_id += 1

        apply_matches = list(re.finditer(r'INFO - Applying edit instructions:\s*\n([^\n]+)', content))
        for match in apply_matches:
            path = match.group(1).strip()
            if not path:
                continue
            turn = Turn(
                turn_id=turn_id,
                action=f'edit {path}',
                observation='',
            )
            turn.action_type = ActionType.MODIFICATION
            turns.append(turn)
            turn_id += 1

        return turns

    def _parse_locations_file(self, file_path: Path, start_id: int) -> List[Turn]:
        """Parse locations.logs file for exploration actions."""
        turns = []
        turn_id = start_id

        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
        except (IOError, UnicodeDecodeError):
            return turns

        # Remove ANSI codes
        content = re.sub(r'\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])', '', content)
        content = re.sub(r'\[\d+m', '', content)

        # Look for file/location search patterns
        search_pattern = r'INFO - (?:Searching|Looking|Finding)[:\s]+([^\n]+)'
        searches = re.findall(search_pattern, content)

        for search in searches:
            turn = Turn(
                turn_id=turn_id,
                thought='',
                action=f"search {search.strip()}",
                observation='',
            )
            turn.action_type = ActionType.EXPLORATION
            turns.append(turn)
            turn_id += 1

        # Look for file views
        view_pattern = r'INFO - (?:Viewing|Reading|Opening)[:\s]+([^\n]+)'
        views = re.findall(view_pattern, content)

        for view in views:
            turn = Turn(
                turn_id=turn_id,
                thought='',
                action=f"view {view.strip()}",
                observation='',
            )
            turn.action_type = ActionType.EXPLORATION
            turns.append(turn)
            turn_id += 1

        return turns

    def parse_file(self, file_path: Path) -> Tuple[List[Turn], Dict[str, Any]]:
        """Parse file - delegates to parse_directory for parent."""
        if file_path.is_dir():
            return self.parse_directory(file_path)
        return [], {'format_type': self.format_type}

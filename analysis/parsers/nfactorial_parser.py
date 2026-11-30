"""
Parser for nfactorial agent format trajectories.

Handles: 20241001_nfactorial, 20241007_nfactorial, 20241030_nfactorial, 20241105_nfactorial

Format: .log files with structured INFO log entries representing agent steps:
  - Searching for keywords: [...]
  - Interested files: ...
  - Potential target files: ...
  - Skeletons: ...
  - Agent requested these code snippets: ...
  - Code snippets: ...
  - Target files: [...]
  - Applying edits: ...
  - <file>/<search>/<replace> blocks
  - Solution #N: ...
"""

import re
from pathlib import Path
from typing import List, Dict, Any, Tuple

from .base import BaseParser, Turn, ActionType


class NFactorialParser(BaseParser):
    """Parser for nfactorial agent trajectory format."""

    format_type = "nfactorial"

    COMPATIBLE_MODELS = ['nfactorial']

    def can_parse(self, file_path: Path, data: Any = None) -> bool:
        """Check if file is nfactorial format."""
        if file_path.suffix != '.log':
            return False

        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read(10000)  # First 10KB is enough for header patterns

            # nfactorial has specific patterns in log header
            has_instance = 'Instance id:' in content
            has_temp = 'Temperature:' in content
            has_nfactorial_specific = ('Searching for keywords:' in content or
                                        'Interested files:' in content or
                                        'Potential target files:' in content or
                                        'Skeletons:' in content)

            return has_instance and has_temp and has_nfactorial_specific
        except Exception:
            return False

    def parse_file(self, file_path: Path) -> Tuple[List[Turn], Dict[str, Any]]:
        """Parse nfactorial format trajectory file."""
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()

        turns = []
        turn_id = 0

        # Strip ANSI color codes from log lines
        content = re.sub(r'\x1b\[\d+m', '', content)

        # Extract prompt: nfactorial logs often have "Instance id: ..." and problem info
        prompt = ''
        system_prompt = ''
        instance_match = re.search(r'Instance id:\s*(.+?)$', content, re.MULTILINE)
        if instance_match:
            prompt = instance_match.group(1).strip()
        # Look for problem statement in header
        problem_match = re.search(r'Problem statement:\s*(.*?)(?=\d{4}-\d{2}-\d{2}|\Z)', content, re.DOTALL)
        if problem_match:
            prompt = problem_match.group(1).strip()

        # Parse structured log steps in order of appearance
        # Each INFO line represents an agent step
        info_pattern = re.compile(
            r'^\d{4}-\d{2}-\d{2} [\d:,]+ - \S+ - INFO - (.+?)$',
            re.MULTILINE
        )

        # Collect all INFO lines with their positions
        info_lines = [(m.start(), m.group(1)) for m in info_pattern.finditer(content)]

        i = 0
        while i < len(info_lines):
            pos, line = info_lines[i]

            # Get text between this INFO line and the next (observation/output)
            next_pos = info_lines[i + 1][0] if i + 1 < len(info_lines) else len(content)
            block_text = content[pos:next_pos]

            turn = None

            if line.startswith('Searching for keywords:'):
                keywords = line.split(':', 1)[1].strip()
                turn = Turn(
                    turn_id=turn_id,
                    thought='Search for relevant keywords',
                    action=f"grep -r {keywords}",
                    observation='',
                )
                turn.action_type = ActionType.EXPLORATION

            elif line.startswith('Interested files:'):
                # Collect file list from subsequent non-INFO lines
                obs = self._get_block_content(content, pos, next_pos, line)
                turn = Turn(
                    turn_id=turn_id,
                    thought='Identify interested files',
                    action='find relevant files',
                    observation=obs,
                )
                turn.action_type = ActionType.EXPLORATION

            elif line.startswith('Potential target files:'):
                obs = self._get_block_content(content, pos, next_pos, line)
                turn = Turn(
                    turn_id=turn_id,
                    thought='Narrow down target files',
                    action='find target files',
                    observation=obs,
                )
                turn.action_type = ActionType.EXPLORATION

            elif line.startswith('Skeletons:'):
                obs = self._get_block_content(content, pos, next_pos, line)
                turn = Turn(
                    turn_id=turn_id,
                    thought='Read file skeletons',
                    action='cat skeleton',
                    observation=obs,
                )
                turn.action_type = ActionType.EXPLORATION

            elif line.startswith('Agent requested these code snippets:'):
                turn = Turn(
                    turn_id=turn_id,
                    thought='Request code snippets',
                    action='search code snippets',
                    observation='',
                )
                turn.action_type = ActionType.EXPLORATION

            elif line.startswith('Code snippets:'):
                obs = self._get_block_content(content, pos, next_pos, line)
                turn = Turn(
                    turn_id=turn_id,
                    thought='Read code snippets',
                    action='cat code snippets',
                    observation=obs,
                )
                turn.action_type = ActionType.EXPLORATION

            elif line.startswith('Target files:'):
                targets = line.split(':', 1)[1].strip()
                turn = Turn(
                    turn_id=turn_id,
                    thought='Select target files for editing',
                    action=f"select targets {targets}",
                    observation='',
                )
                turn.action_type = ActionType.EXPLORATION

            elif line.startswith('Applying edits:'):
                # Look for <file>/<search>/<replace> blocks after this line
                edit_block = content[pos:next_pos]
                edit_turns = self._parse_edit_block(edit_block, turn_id)
                if edit_turns:
                    turns.extend(edit_turns)
                    turn_id += len(edit_turns)
                    i += 1
                    continue

            elif line.startswith('Solution #'):
                sol_match = re.match(r'Solution #(\d+):', line)
                sol_num = sol_match.group(1) if sol_match else '?'
                turn = Turn(
                    turn_id=turn_id,
                    thought=f'Solution attempt #{sol_num}',
                    action='generate patch',
                    observation='',
                )
                turn.action_type = ActionType.MODIFICATION

            elif line.startswith('Reset workspace'):
                turn = Turn(
                    turn_id=turn_id,
                    thought='Reset for next attempt',
                    action='git checkout .',
                    observation='',
                )
                turn.action_type = ActionType.UTILITY

            if turn:
                turns.append(turn)
                turn_id += 1

            i += 1

        # Also extract <file>/<search>/<replace> blocks not under "Applying edits"
        # (some logs have them standalone)
        if not any(t.action.startswith('str_replace') for t in turns):
            edit_pattern = r'<file>(.*?)</file>\s*<search>(.*?)</search>\s*<replace>(.*?)</replace>'
            edits = re.findall(edit_pattern, content, re.DOTALL)
            for file_path_str, search_content, replace_content in edits:
                file_path_str = file_path_str.strip()
                turn = Turn(
                    turn_id=turn_id,
                    thought=f"Edit {file_path_str}",
                    action=f"str_replace {file_path_str}",
                    observation=f"Search:\n{search_content.strip()}\n\nReplace:\n{replace_content.strip()}",
                )
                turn.action_type = ActionType.MODIFICATION
                turns.append(turn)
                turn_id += 1

        # Extract final patch if present
        patch = ""
        patch_match = re.search(r'Final patch:\s*(diff --git.*?)(?=\d{4}-\d{2}-\d{2}|$)', content, re.DOTALL)
        if patch_match:
            patch = patch_match.group(1).strip()

        return turns, {
            'format_type': self.format_type,
            'exit_status': '',
            'patch': patch,
            'prompt': prompt,
            'system_prompt': system_prompt,
        }

    def _get_block_content(self, content: str, pos: int, next_pos: int, header_line: str) -> str:
        """Get the multi-line content after an INFO header line."""
        # Skip past the INFO line itself
        block = content[pos:next_pos]
        lines = block.split('\n')
        # Skip the first line (the INFO line) and collect non-INFO lines
        obs_lines = []
        for line in lines[1:]:
            # Stop at next INFO line
            if re.match(r'^\d{4}-\d{2}-\d{2} [\d:,]+ - ', line):
                break
            obs_lines.append(line)
        return '\n'.join(obs_lines).strip()

    def _parse_edit_block(self, block: str, start_turn_id: int) -> List[Turn]:
        """Parse <file>/<search>/<replace> blocks from an edit block."""
        turns = []
        turn_id = start_turn_id

        edit_pattern = r'<file>(.*?)</file>\s*<search>(.*?)</search>\s*<replace>(.*?)</replace>'
        edits = re.findall(edit_pattern, block, re.DOTALL)

        for file_path_str, search_content, replace_content in edits:
            file_path_str = file_path_str.strip()
            turn = Turn(
                turn_id=turn_id,
                thought=f"Edit {file_path_str}",
                action=f"str_replace {file_path_str}",
                observation=f"Search:\n{search_content.strip()}\n\nReplace:\n{replace_content.strip()}",
            )
            turn.action_type = ActionType.MODIFICATION
            turns.append(turn)
            turn_id += 1

        return turns

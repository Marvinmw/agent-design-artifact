"""
Parser for CodeStory/Midwit agent format trajectories.

Handles: 20241221_codestory_midwit_claude-3-5-sonnet_swe-search

Format: .log files with MCTS tree structure and Action/Observation sections.
"""

import re
from pathlib import Path
from typing import List, Dict, Any, Tuple

from .base import BaseParser, Turn, ActionType


class CodeStoryParser(BaseParser):
    """Parser for CodeStory/Midwit agent trajectory format."""

    format_type = "codestory"

    COMPATIBLE_MODELS = ['codestory', 'midwit']

    def can_parse(self, file_path: Path, data: Any = None) -> bool:
        """Check if file is CodeStory format."""
        if file_path.suffix != '.log':
            return False

        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read(5000)

            # CodeStory has MCTS tree and Action Taken/Observation sections
            has_mcts = 'MCTS Tree' in content or 'Node (' in content
            has_action = '## Action Taken:' in content
            has_observation = '## Observation:' in content

            return has_mcts and has_action and has_observation
        except Exception:
            return False

    def parse_file(self, file_path: Path) -> Tuple[List[Turn], Dict[str, Any]]:
        """Parse CodeStory format trajectory file."""
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()

        # Remove ANSI color codes
        ansi_escape = re.compile(r'\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])')
        content = ansi_escape.sub('', content)
        content = re.sub(r'\[\d+m', '', content)

        turns = []
        turn_id = 0

        # Extract prompt: text before the first "## Action Taken:" (the task description/context)
        prompt = ""
        system_prompt = ""
        first_action_pos = content.find('## Action Taken:')
        if first_action_pos > 0:
            preamble = content[:first_action_pos].strip()
            if preamble:
                prompt = preamble

        last_observation = ""  # Tracks previous observation (input for next turn)

        # Split by "## Action Taken:" sections
        sections = content.split('## Action Taken:')

        for section in sections[1:]:  # Skip first part before any action
            # Extract action
            action_end = section.find('## Observation:')
            if action_end == -1:
                action_end = section.find('## Reward:')
            if action_end == -1:
                action_end = len(section)

            action_text = section[:action_end].strip()

            # The full section is the response (action + observation together form the turn)
            current_response = action_text

            # Clean up action text
            action_text = action_text.strip('"').strip()

            # Skip error entries
            if 'Errored when getting action' in action_text or action_text.startswith('Errored('):
                continue

            action = self._extract_action(action_text)

            # Extract observation
            observation = ""
            obs_start = section.find('## Observation:')
            if obs_start != -1:
                obs_text = section[obs_start + len('## Observation:'):]
                obs_end = obs_text.find('## Reward:')
                if obs_end == -1:
                    obs_end = obs_text.find('## Action Taken:')
                if obs_end == -1:
                    obs_end = len(obs_text)
                observation = obs_text[:obs_end].strip()

            if action and action != 'Errored when getting action':
                turn = Turn(
                    turn_id=turn_id,
                    input=last_observation,
                    response=current_response,
                    thought='',
                    action=action,
                    observation=observation,
                )
                if 'setup.py build_ext' in action or 'build_ext --inplace' in action:
                    turn.action_type = ActionType.UTILITY
                else:
                    turn.action_type = self.classifier.classify(action)
                turns.append(turn)
                turn_id += 1
                last_observation = observation

        return turns, {
            'format_type': self.format_type,
            'exit_status': '',
            'patch': '',
            'prompt': prompt,
            'system_prompt': system_prompt,
        }

    def _extract_action(self, action_text: str) -> str:
        """Extract a classifiable action string from the tool payload."""
        tool_name_match = re.search(r'tool_input_partial:\s*([A-Za-z_][A-Za-z0-9_:]*)\(', action_text)
        if not tool_name_match:
            return action_text

        tool_name = tool_name_match.group(1)

        if tool_name == 'ListFiles':
            path_match = re.search(r'directory_path:\s*\\"([^\\"]+)\\"|directory_path:\s*"([^"]+)"', action_text)
            path = self._first_group(path_match)
            return f"ls {path}".strip() if path else 'ls'

        if tool_name in ('OpenFile', 'ReadFile'):
            path_match = re.search(r'(?:fs_)?file_path:\s*\\"([^\\"]+)\\"|(?:fs_)?file_path:\s*"([^"]+)"', action_text)
            path = self._first_group(path_match)
            return f"cat {path}".strip() if path else 'cat'

        if tool_name == 'SearchFileContentWithRegex':
            pattern_match = re.search(r'regex_pattern:\s*\\"([^\\"]+)\\"|regex_pattern:\s*"([^"]+)"', action_text)
            path_match = re.search(r'file_path:\s*\\"([^\\"]+)\\"|file_path:\s*"([^"]+)"', action_text)
            pattern = self._first_group(pattern_match)
            path = self._first_group(path_match)
            if pattern and path:
                return f"grep {pattern} {path}"
            if pattern:
                return f"grep {pattern}"
            return 'grep'

        if tool_name == 'TerminalCommand':
            cmd_match = re.search(r'command:\s*\\"([^\\"]+)\\"|command:\s*"([^"]+)"', action_text)
            cmd = self._first_group(cmd_match)
            return cmd if cmd else 'bash'

        if tool_name == 'CodeEditorParameters':
            command_match = re.search(r'command:\s*([A-Za-z_]+)', action_text)
            edit_command = command_match.group(1).lower() if command_match else ''
            path_match = re.search(r'path:\s*\\"([^\\"]+)\\"|path:\s*"([^"]+)"', action_text)
            path = self._first_group(path_match)
            if edit_command in ('create', 'strreplace', 'insert', 'replace', 'delete'):
                verb = 'create' if edit_command == 'create' else 'edit'
                return f"{verb} {path}".strip() if path else verb
            return f"edit {path}".strip() if path else 'edit'

        if tool_name == 'AttemptCompletion':
            return 'submit'

        return tool_name

    def _first_group(self, match: re.Match) -> str:
        """Return the first non-empty capture group from a regex match."""
        if not match:
            return ''
        for group in match.groups():
            if group:
                return group
        return ''

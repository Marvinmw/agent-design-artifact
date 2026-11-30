"""
Parser for MASAI agent format trajectories.

Handles: 20240612_MASAI_gpt4o

Format: .log files with XML-like tags (<reasoning>, <action>) and section separators.
"""

import re
from pathlib import Path
from typing import List, Dict, Any, Tuple

from .base import BaseParser, Turn, ActionType


class MASAIParser(BaseParser):
    """Parser for MASAI agent trajectory format."""

    format_type = "masai"

    COMPATIBLE_MODELS = ['MASAI']

    def can_parse(self, file_path: Path, data: Any = None) -> bool:
        """Check if file is MASAI format."""
        if file_path.suffix != '.log':
            return False

        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read(300000)

            # MASAI has Template Generation Agent Prompt and <reasoning> tags
            markers = [
                'Template Generation Agent Prompt:',
                '<reasoning>',
                '<action>',
            ]
            return sum(1 for m in markers if m in content) >= 2
        except Exception:
            return False

    def parse_file(self, file_path: Path) -> Tuple[List[Turn], Dict[str, Any]]:
        """Parse MASAI format trajectory file."""
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()

        turns = []
        turn_id = 0

        # Extract prompt and system_prompt
        prompt = ""
        system_prompt = ""
        prompt_match = re.search(r'Template Generation Agent Prompt:\s*(.*?)(?=<reasoning>|$)', content, re.DOTALL)
        if prompt_match:
            prompt = prompt_match.group(1).strip()
        # Look for system-level instructions before the first prompt
        sys_match = re.search(r'^(.*?)(?=Template Generation Agent Prompt:)', content, re.DOTALL)
        if sys_match:
            sys_text = sys_match.group(1).strip()
            if sys_text:
                system_prompt = sys_text

        response_blocks = self._extract_response_blocks(content)
        previous_observation = ""

        for block in response_blocks:
            thought_match = re.search(r'<reasoning>(.*?)</reasoning>', block, re.DOTALL)
            action_match = re.search(r'<action>(.*?)</action>', block, re.DOTALL)
            if not action_match:
                continue

            thought = thought_match.group(1).strip() if thought_match else ""
            raw_action = action_match.group(1).strip()
            action = self._normalize_action(raw_action, block)
            if not action:
                continue

            observation = self._extract_observation_after_block(content, block)
            response_raw = block.strip()

            turn = Turn(
                turn_id=turn_id,
                input=previous_observation,
                response=response_raw,
                thought=thought,
                action=action,
                observation=observation,
            )
            if action == 'submit' or self._is_utility_command(action):
                turn.action_type = ActionType.UTILITY
            else:
                turn.action_type = self.classifier.classify(action)
            turns.append(turn)
            turn_id += 1
            previous_observation = observation

        return turns, {
            'format_type': self.format_type,
            'exit_status': '',
            'patch': '',
            'prompt': prompt,
            'system_prompt': system_prompt,
        }

    def _extract_response_blocks(self, content: str) -> List[str]:
        """Extract only real agent response blocks, excluding prompt examples."""
        pattern = re.compile(
            r'^=+\s.*?Agent Model response:\s*\n(.*?)(?=^=+\s.*?(?:Agent Prompt:|Agent Model response:|Localization Logs:|Ranking response:|Parsed the ranking:|Final ranking:|Patch description for testcase|Cost:|Token counts:)|\Z)',
            re.MULTILINE | re.DOTALL,
        )
        return [m.group(1).strip() for m in pattern.finditer(content)]

    def _normalize_action(self, raw_action: str, block: str) -> str:
        """Map MASAI action tags and parameters to classifiable actions."""
        action_name = raw_action.strip().upper()

        if action_name == 'LIST':
            folder = self._extract_tag(block, 'folder')
            return f"ls {folder}".strip() if folder else 'ls'

        if action_name in ('READ', 'EDIT/READ'):
            file_path = self._extract_tag(block, 'file')
            function_name = self._extract_tag(block, 'function')
            if file_path:
                return f"cat {file_path}".strip()
            if function_name:
                return f"search {function_name}".strip()
            return 'cat'

        if action_name in ('WRITE', 'ADD', 'EDIT'):
            file_path = self._extract_tag(block, 'file')
            verb = 'create' if action_name in ('WRITE', 'ADD') else 'edit'
            return f"{verb} {file_path}".strip() if file_path else verb

        if action_name == 'COMMAND':
            command = self._extract_tag(block, 'command') or self._extract_tag(block, 'file')
            return command.strip()

        if action_name == 'DONE':
            return 'submit'

        return raw_action.strip()

    def _extract_tag(self, text: str, tag: str) -> str:
        """Extract the first matching XML-like tag content."""
        match = re.search(rf'<{tag}>(.*?)</{tag}>', text, re.DOTALL)
        return match.group(1).strip() if match else ''

    def _extract_observation_after_block(self, content: str, block: str) -> str:
        """Extract following log output as observation."""
        block_pos = content.find(block)
        if block_pos == -1:
            return ''
        start = block_pos + len(block)
        next_marker = re.search(r'^=+\s.*?(?:Agent Prompt:|Agent Model response:|Localization Logs:|Ranking response:|Parsed the ranking:|Final ranking:)', content[start:], re.MULTILINE)
        if next_marker:
            obs = content[start:start + next_marker.start()]
        else:
            obs = content[start:]
        obs = re.sub(r'^=+\s*$', '', obs, flags=re.MULTILINE)
        return obs.strip()

    def _is_utility_command(self, action: str) -> bool:
        """Recognize environment/setup commands that should be utility."""
        lowered = action.lower()
        return any(token in lowered for token in (
            'setup.py build',
            'setup.py install',
            'setup.py develop',
            'setup.py build_ext',
            'python -m venv',
            'python3.6 -m venv',
            'python3.9 -m venv',
        ))

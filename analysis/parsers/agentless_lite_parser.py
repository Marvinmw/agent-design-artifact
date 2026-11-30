"""
Parser for Agentless Lite format trajectories.

Handles: 20250214_agentless_lite_o3_mini

Format: .log files similar to standard agentless but with variations.
"""

import ast
import re
from pathlib import Path
from typing import List, Dict, Any, Tuple

from .base import BaseParser, Turn, ActionType


class AgentlessLiteParser(BaseParser):
    """Parser for Agentless Lite trajectory format."""

    format_type = "agentless_lite"

    COMPATIBLE_MODELS = ['agentless_lite', 'agentless']

    def can_parse(self, file_path: Path, data: Any = None) -> bool:
        """Check if file is Agentless Lite format."""
        if file_path.suffix != '.log':
            return False

        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read(5000)

            if 'MCTS Tree' in content and '## Action Taken:' in content:
                return False

            if all(marker in content for marker in ('TASK:', 'ACTION:', 'OBSERVATION:')):
                return False

            has_edit_blocks = 'Begin Edit Block' in content and '<<<<<<< SEARCH' in content
            has_api_response = (
                'Starting retrieval for instance ' in content and
                'API response ChatCompletion(' in content and
                ('<<<<<<< SEARCH' in content or 'SEARCH/REPLACE' in content)
            )
            has_agentless_markers = (
                'Starting retrieval for instance ' in content or
                'SEARCH/REPLACE' in content or
                'Begin Edit Block' in content or
                'API response ChatCompletion(' in content
            )

            # Be strict here because many log formats also contain generic "Step" / "edit" text.
            return has_agentless_markers and (has_edit_blocks or has_api_response)
        except Exception:
            return False

    def parse_file(self, file_path: Path) -> Tuple[List[Turn], Dict[str, Any]]:
        """Parse Agentless Lite format trajectory file."""
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()

        turns = []
        turn_id = 0

        # Extract prompt and system_prompt from content
        prompt = ""
        system_prompt = ""
        prompt_match = re.search(r'(?:^|\n)(.*?)(?=(?:Step|STEP)\s*\d+)', content, re.DOTALL)
        if prompt_match:
            prompt = prompt_match.group(1).strip()

        # Stage 1: Retrieval phase (file discovery + embedding retrieval)
        has_retrieval = 'Starting retrieval' in content
        if has_retrieval:
            # Count retrieved files/sections
            file_count_match = re.search(r'Retrieved (\d+) files', content)
            section_count_match = re.search(r'Retrieved (\d+) sections', content)
            obs_parts = []
            if section_count_match:
                obs_parts.append(f"Retrieved {section_count_match.group(1)} code sections")
            if file_count_match:
                obs_parts.append(f"{file_count_match.group(1)} files")
            observation = ', '.join(obs_parts) if obs_parts else "Retrieved relevant code context"

            turn = Turn(
                turn_id=turn_id,
                thought="Retrieving relevant code via embedding search",
                action="retrieve_context",
                observation=observation,
                response="",
            )
            turn.action_type = ActionType.EXPLORATION
            turns.append(turn)
            turn_id += 1

        # Stage 2: API responses (ChatCompletion repair attempts)
        api_responses = self._extract_api_responses(content)
        for i, response_text in enumerate(api_responses):
            action = self._extract_search_replace_action(response_text)
            if not action:
                # Even without a clear file target, the API call is a repair attempt
                if '<<<<<<< SEARCH' in response_text or 'SEARCH/REPLACE' in response_text:
                    action = 'apply_search_replace'
                else:
                    continue

            thought = self._extract_api_thought(response_text)
            observation = self._extract_search_replace_block(response_text)
            turn = Turn(
                turn_id=turn_id,
                response=response_text,
                thought=thought,
                action=action,
                observation=observation,
            )
            turn.action_type = ActionType.MODIFICATION
            turns.append(turn)
            turn_id += 1

        if turns:
            patch = self._extract_search_replace_block(api_responses[-1]) if api_responses else ''
            return turns, {
                'format_type': self.format_type,
                'exit_status': 'submitted' if patch else '',
                'patch': patch,
                'prompt': prompt,
                'system_prompt': system_prompt,
            }

        # Pattern 1: Step-based structure
        step_pattern = r'(?:Step|STEP)\s*(\d+)[:\s]+(.*?)(?=(?:Step|STEP)\s*\d+|$)'
        steps = re.findall(step_pattern, content, re.DOTALL | re.IGNORECASE)

        for step_num, step_content in steps:
            # Extract action from step content
            action = self._extract_action(step_content)
            thought = self._extract_thought(step_content)

            if action:
                turn = Turn(
                    turn_id=turn_id,
                    response=step_content.strip(),
                    thought=thought,
                    action=action,
                    observation='',
                )
                turn.action_type = self.classifier.classify(action)
                turns.append(turn)
                turn_id += 1

        # Pattern 2: File edit patterns
        if not turns:
            edit_pattern = r'(?:Editing|Modifying|Patching)\s+(?:file\s+)?["\']?([^"\':\n]+)["\']?'
            edits = re.findall(edit_pattern, content, re.IGNORECASE)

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

        # Pattern 3: Search/locate patterns (only if no turns found yet)
        if turns:
            return turns, {
                'format_type': self.format_type,
                'exit_status': '',
                'patch': '',
                'prompt': prompt,
                'system_prompt': system_prompt,
            }

        # Pattern 3: batch API edit blocks
        file_markers = re.findall(r'###\s+([^\n\\]+)', content)

        for file_name in file_markers:
            turn = Turn(
                turn_id=turn_id,
                thought='',
                action=f"edit {file_name.strip()}",
                observation='',
            )
            turn.action_type = ActionType.MODIFICATION
            turns.append(turn)
            turn_id += 1

        if turns:
            return turns, {
                'format_type': self.format_type,
                'exit_status': '',
                'patch': '',
                'prompt': prompt,
                'system_prompt': system_prompt,
            }

        search_pattern = r'(?:Searching|Locating|Finding)\s+(?:for\s+)?["\']?([^"\':\n]+)["\']?'
        searches = re.findall(search_pattern, content, re.IGNORECASE)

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

        return turns, {
            'format_type': self.format_type,
            'exit_status': '',
            'patch': '',
            'prompt': prompt,
            'system_prompt': system_prompt,
        }

    def _extract_api_responses(self, content: str) -> List[str]:
        """Extract ChatCompletion message content from log lines."""
        pattern = re.compile(
            r"message=ChatCompletionMessage\(content=(?P<quote>['\"])(?P<body>.*?)(?P=quote),\s*refusal=",
            re.DOTALL,
        )
        responses = []
        for match in pattern.finditer(content):
            quote = match.group('quote')
            body = match.group('body')
            try:
                responses.append(ast.literal_eval(f"{quote}{body}{quote}"))
            except (SyntaxError, ValueError):
                responses.append(body.encode('utf-8', 'ignore').decode('unicode_escape', 'ignore'))
        return responses

    def _extract_search_replace_action(self, response_text: str) -> str:
        """Map search/replace responses into a classifiable edit action."""
        file_match = re.search(r'^###\s+([^\n]+)$', response_text, re.MULTILINE)
        if file_match:
            return f"edit {file_match.group(1).strip()}"

        if '<<<<<<< SEARCH' in response_text:
            return 'apply_search_replace'

        return ''

    def _extract_search_replace_block(self, response_text: str) -> str:
        """Extract the final edit block used as patch/observation."""
        block_match = re.search(r'```(?:python)?\n(.*?)\n```', response_text, re.DOTALL)
        if block_match:
            return block_match.group(1).strip()
        return response_text.strip()

    def _extract_api_thought(self, response_text: str) -> str:
        """Use the prose before the edit block as the turn thought."""
        thought = response_text.split('```', 1)[0].strip()
        return thought[:2000]

    def _extract_action(self, content: str) -> str:
        """Extract action from step content."""
        # Look for common action patterns
        patterns = [
            r'(?:run|execute|command)[:\s]+(.+?)(?:\n|$)',
            r'(?:edit|modify|patch)\s+(?:file\s+)?([^\n]+)',
            r'(?:search|find|locate)\s+(?:for\s+)?([^\n]+)',
            r'(?:view|read|open)\s+(?:file\s+)?([^\n]+)',
        ]

        for pattern in patterns:
            match = re.search(pattern, content, re.IGNORECASE)
            if match:
                return match.group(1).strip()

        # Return first meaningful line
        lines = [l.strip() for l in content.split('\n') if l.strip() and len(l.strip()) > 5]
        return lines[0] if lines else ''

    def _extract_thought(self, content: str) -> str:
        """Extract thought/reasoning from step content."""
        # Look for reasoning markers
        patterns = [
            r'(?:reasoning|thought|thinking)[:\s]+(.+?)(?:\n\n|$)',
            r'(?:because|since|therefore)[:\s]+(.+?)(?:\n|$)',
        ]

        for pattern in patterns:
            match = re.search(pattern, content, re.IGNORECASE | re.DOTALL)
            if match:
                return match.group(1).strip()

        return ''

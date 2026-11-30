"""
Parser for Devlo agent format trajectories.

Handles: 20241108_devlo, 20241213_devlo, 20250519_devlo

Format: .log files with alternating "Thought:" and "Response:" blocks.
"""

import re
from pathlib import Path
from typing import List, Dict, Any, Tuple

from .base import BaseParser, Turn, ActionType


class DevloParser(BaseParser):
    """Parser for Devlo agent trajectory format."""

    format_type = "devlo"

    COMPATIBLE_MODELS = ['devlo']

    def can_parse(self, file_path: Path, data: Any = None) -> bool:
        """Check if file is Devlo format."""
        if file_path.suffix != '.log':
            return False

        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                first_content = f.read(6000)

            # Devlo format 1: Thought: and Response: blocks
            has_thought_v1 = 'Thought:' in first_content
            has_response_v1 = 'Response:' in first_content

            # Devlo format 2: THOUGHT/THOUGHTS and RESPONSE with asterisk separators
            has_thought_v2 = ('THOUGHT' in first_content or 'THOUGHTS' in first_content) and '***' in first_content
            has_response_v2 = 'RESPONSE' in first_content and '***' in first_content

            return (has_thought_v1 and has_response_v1) or (has_thought_v2 and has_response_v2)
        except Exception:
            return False

    def parse_file(self, file_path: Path) -> Tuple[List[Turn], Dict[str, Any]]:
        """Parse Devlo format trajectory file."""
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()

        # Extract prompt and system_prompt from content
        self._prompt = ""
        self._system_prompt = ""
        # Look for initial task/issue description before first Thought/THOUGHT block
        if 'THOUGHT' in content and '***' in content:
            preamble_match = re.search(r'^(.*?)(?=\*{10,})', content, re.DOTALL)
        else:
            preamble_match = re.search(r'^(.*?)(?=Thought:)', content, re.DOTALL)
        if preamble_match:
            self._prompt = preamble_match.group(1).strip()

        # Detect format version
        if 'THOUGHT' in content and '***' in content:
            return self._parse_format_v2(content)

        return self._parse_format_v1(content)

    def _parse_format_v1(self, content: str) -> Tuple[List[Turn], Dict[str, Any]]:
        """Parse Devlo format v1 with Thought:/Response: markers."""
        turns = []
        turn_id = 0

        # Split content into thought-response pairs using regex
        # Pattern: Find all "Thought:" blocks followed by their content
        thought_pattern = r'Thought:\s*(.*?)(?=Response:|Thought:|$)'
        response_pattern = r'Response:\s*(.*?)(?=Thought:|$)'

        thoughts = list(re.finditer(thought_pattern, content, re.DOTALL))
        responses = list(re.finditer(response_pattern, content, re.DOTALL))

        # Pair thoughts with subsequent responses
        consumed_responses = set()
        for i, thought_match in enumerate(thoughts):
            thought_text = thought_match.group(1).strip()

            # Find the corresponding response (after this thought)
            observation = ""
            raw_response = ""
            thought_end = thought_match.end()

            for j, resp_match in enumerate(responses):
                if j in consumed_responses:
                    continue
                if resp_match.start() > thought_match.start():
                    # Check if there's another thought before this response
                    if i + 1 < len(thoughts) and resp_match.start() > thoughts[i + 1].start():
                        break
                    observation = resp_match.group(1).strip()
                    raw_response = resp_match.group(0).strip()
                    consumed_responses.add(j)
                    break

            # Extract action from thought text
            thought, action = self._extract_thought_action(thought_text)

            if not action:
                # Look for tool-call patterns embedded in the thought text
                tool_patterns = [
                    (r'(view_file|open_file)\s*\((.*?)\)', 'view_file'),
                    (r'(edit_file|str_replace)\s*\((.*?)\)', 'edit_file'),
                    (r'(bash|execute_command|run_command)\s*\((.*?)\)', 'bash'),
                    (r'(search|search_dir|search_file|grep_search|find_file)\s*\((.*?)\)', 'search'),
                    (r'(create_file|write_file)\s*\((.*?)\)', 'create file'),
                ]
                for pattern, tool_name in tool_patterns:
                    m = re.search(pattern, thought_text, re.DOTALL | re.IGNORECASE)
                    if m:
                        action = m.group(0)
                        # Use text before the tool call as thought
                        pre_tool = thought_text[:m.start()].strip()
                        if pre_tool:
                            thought = pre_tool
                        break

            if not action:
                # Try to infer action from response content
                if observation:
                    if 'cat -n' in observation or 'Here\'s the result' in observation:
                        action = 'view file'
                    elif 'find' in thought_text.lower() or 'search' in thought_text.lower():
                        action = 'search'
                    elif 'create' in thought_text.lower() or 'write' in thought_text.lower():
                        action = 'edit file'
                    # Skip if we can't identify any real action
                    # (transition phrases like "Let's run it:" are not actions)

            if action:
                turn = Turn(
                    turn_id=turn_id,
                    response=thought_text,
                    thought=thought if thought else thought_text,
                    action=action,
                    observation=observation,
                )
                turn.action_type = self.classifier.classify(action)
                turns.append(turn)
                turn_id += 1

        return turns, {
            'format_type': self.format_type,
            'exit_status': '',
            'patch': '',
            'prompt': getattr(self, '_prompt', ''),
            'system_prompt': getattr(self, '_system_prompt', ''),
        }

    def _parse_format_v2(self, content: str) -> Tuple[List[Turn], Dict[str, Any]]:
        """Parse Devlo format v2 with THOUGHT/RESPONSE blocks separated by asterisks.

        Two sub-formats:
        - v2a (20241213_devlo): THOUGHT → content → RESPONSE → observation
        - v2b (20250519_devlo): THOUGHTS → content, then RESPONSE → action intent,
          TOOL RESPONSE → observation (repeating RESPONSE/TOOL RESPONSE pairs)
        """
        has_tool_response = 'TOOL RESPONSE' in content
        if has_tool_response:
            return self._parse_format_v2b(content)
        return self._parse_format_v2a(content)

    def _parse_format_v2a(self, content: str) -> Tuple[List[Turn], Dict[str, Any]]:
        """Parse Devlo v2a: THOUGHT → content → RESPONSE → observation."""
        turns = []
        turn_id = 0

        blocks = re.split(r'\*{10,}\s*\n', content)

        current_thought = ""
        current_thought_raw = ""
        current_action = ""
        expecting = "thought"

        for block in blocks:
            block = block.strip()
            if not block:
                continue

            if block in ('THOUGHT', 'THOUGHTS'):
                expecting = "thought_content"
            elif block == 'RESPONSE':
                expecting = "response_content"
            elif expecting == "thought_content":
                current_thought_raw = block
                current_thought = block
                thought, action = self._extract_thought_action(block)
                if thought:
                    current_thought = thought
                if action:
                    current_action = action
                expecting = "response"
            elif expecting == "response_content":
                observation = block

                if current_thought:
                    if not current_action:
                        if 'find' in current_thought.lower() or '.py' in observation:
                            current_action = 'search files'
                        elif 'cat' in observation or 'result of running' in observation.lower():
                            current_action = 'view file'
                        elif 'create' in current_thought.lower() or 'edit' in current_thought.lower():
                            current_action = 'edit file'
                        else:
                            current_action = 'analyze'

                    turn = Turn(
                        turn_id=turn_id,
                        response=current_thought_raw,
                        thought=current_thought,
                        action=current_action,
                        observation=observation,
                    )
                    turn.action_type = self.classifier.classify(current_action)
                    turns.append(turn)
                    turn_id += 1

                current_thought = ""
                current_thought_raw = ""
                current_action = ""
                expecting = "thought"

        if current_thought and current_action:
            turn = Turn(
                turn_id=turn_id,
                response=current_thought_raw,
                thought=current_thought,
                action=current_action,
                observation='',
            )
            turn.action_type = self.classifier.classify(current_action)
            turns.append(turn)

        return turns, {
            'format_type': self.format_type,
            'exit_status': '',
            'patch': '',
            'prompt': getattr(self, '_prompt', ''),
            'system_prompt': getattr(self, '_system_prompt', ''),
        }

    def _parse_format_v2b(self, content: str) -> Tuple[List[Turn], Dict[str, Any]]:
        """Parse Devlo v2b: THOUGHTS blocks are rare reflections.
        RESPONSE blocks are agent action intents.
        TOOL RESPONSE blocks are observations.
        Each RESPONSE + TOOL RESPONSE pair = one turn.
        """
        turns = []
        turn_id = 0

        blocks = re.split(r'\*{10,}\s*\n', content)

        current_thought = ""   # From RESPONSE block (agent intent)
        current_response_raw = ""  # Full raw RESPONSE block content
        pending_thoughts = ""  # From THOUGHTS block (rare reflections)
        block_type = None

        for block in blocks:
            block = block.strip()
            if not block:
                continue

            if block == 'THOUGHTS':
                block_type = 'thoughts_content'
            elif block == 'RESPONSE':
                block_type = 'response_content'
            elif block == 'TOOL RESPONSE':
                block_type = 'tool_response_content'
            elif block_type == 'thoughts_content':
                # Rare reflection block - save as context for next turns
                pending_thoughts = block
                block_type = None
            elif block_type == 'response_content':
                # Agent's action intent - this is the thought/action
                current_response_raw = block
                current_thought = block
                if pending_thoughts:
                    current_thought = pending_thoughts + ' | ' + current_thought
                    pending_thoughts = ""
                block_type = None
            elif block_type == 'tool_response_content':
                # Tool output - this completes a turn
                observation = block

                if current_thought:
                    action = self._infer_action_from_v2b(current_thought, observation)

                    turn = Turn(
                        turn_id=turn_id,
                        response=current_response_raw,
                        thought=current_thought,
                        action=action,
                        observation=observation,
                    )
                    turn.action_type = self.classifier.classify(action)
                    turns.append(turn)
                    turn_id += 1

                current_thought = ""
                current_response_raw = ""
                block_type = None

        # Flush pending turn (RESPONSE without TOOL RESPONSE)
        if current_thought:
            action = self._infer_action_from_v2b(current_thought, '')
            turn = Turn(
                turn_id=turn_id,
                response=current_response_raw,
                thought=current_thought,
                action=action,
                observation='',
            )
            turn.action_type = self.classifier.classify(action)
            turns.append(turn)

        return turns, {
            'format_type': self.format_type,
            'exit_status': '',
            'patch': '',
            'prompt': getattr(self, '_prompt', ''),
            'system_prompt': getattr(self, '_system_prompt', ''),
        }

    def _infer_action_from_v2b(self, thought: str, observation: str) -> str:
        """Infer action type from v2b RESPONSE text and TOOL RESPONSE content."""
        thought_lower = thought.lower()
        obs_lower = observation.lower()

        # First try extracting action from RESPONSE text
        _, action = self._extract_thought_action(thought)
        if action:
            return action

        # Infer from observation content patterns
        if observation:
            if "here's the result of running `cat -n`" in obs_lower:
                return 'view file'
            if 'file created successfully at:' in obs_lower:
                return 'create file'
            if 'the file' in obs_lower and 'has been edited' in obs_lower:
                return 'edit file'
            if re.search(r'(?:test session starts|PASSED|FAILED|ERROR|tests? (?:passed|failed))', observation):
                return 'run tests'
            # grep-style output: lines with "NNN:content"
            if re.search(r'^\d+:', observation, re.MULTILINE) and len(observation.split('\n')) > 2:
                return 'search code'
            # File path listings
            if re.search(r'^\./\S+', observation, re.MULTILINE) and len(observation.split('\n')) > 3:
                return 'search files'

        # Infer from RESPONSE thought text
        if re.search(r'\b(?:look at|examine|read|view|open|check)\b.*\b(?:file|code|source|content)', thought_lower):
            return 'view file'
        if re.search(r'\b(?:find|search|grep|locate)\b', thought_lower):
            return 'search code'
        if re.search(r'\b(?:edit|modify|change|update|fix|replace|patch|create|write|add)\b.*\b(?:file|code|line|function|class|method)', thought_lower):
            return 'edit file'
        if re.search(r'\b(?:run|execute)\b.*\b(?:test|pytest|unittest)', thought_lower):
            return 'run tests'
        if re.search(r'\b(?:run|execute|try)\b', thought_lower):
            return 'execute command'
        if re.search(r'\b(?:look|see|check|examine|understand|analyze|trace|debug)\b', thought_lower):
            return 'view file'

        return 'analyze'

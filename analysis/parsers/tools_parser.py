"""
Parser for tools_claude agent format trajectories.

Handles: 20241022_tools_claude-3-5-haiku, 20241022_tools_claude-3-5-sonnet-updated,
         20250224_tools_claude-3-7-sonnet, 20250522_tools_claude-4-opus, 20250522_tools_claude-4-sonnet

Format 1: .log files with colored THOUGHT/ACTION/OBSERVATION markers and ANSI codes.
Format 2: .txt files with <invoke name="bash">/<invoke name="str_replace_editor"> XML tags
           and <function_results> blocks.
"""

import re
from pathlib import Path
from typing import List, Dict, Any, Tuple

from .base import BaseParser, Turn, ActionType


class ToolsParser(BaseParser):
    """Parser for tools_claude agent trajectory format."""

    format_type = "tools"

    COMPATIBLE_MODELS = ['tools_claude']

    def can_parse(self, file_path: Path, data: Any = None) -> bool:
        """Check if file is tools_claude format."""
        if file_path.suffix == '.log':
            return self._can_parse_log(file_path)
        elif file_path.suffix == '.txt':
            return self._can_parse_txt(file_path)
        return False

    def _can_parse_log(self, file_path: Path) -> bool:
        """Check for .log format with ANSI THOUGHT/ACTION/OBSERVATION markers."""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read(30000)
            return ('[32mTHOUGHT:' in content or 'THOUGHT:' in content) and \
                   ('[32mACTION' in content or 'ACTION (' in content) and \
                   ('[34mOBSERVATION:' in content or 'OBSERVATION:' in content)
        except Exception:
            return False

    def _can_parse_txt(self, file_path: Path) -> bool:
        """Check for .txt format with <invoke> or <invoke> XML tags."""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read(10000)
            has_invoke = 'invoke name=' in content  # matches both <invoke and <invoke
            has_results = 'function_results>' in content  # matches both variants
            return has_invoke and has_results
        except Exception:
            return False

    def parse_file(self, file_path: Path) -> Tuple[List[Turn], Dict[str, Any]]:
        """Parse tools_claude format trajectory file."""
        # Store prompt/system_prompt for sub-methods to populate
        self._prompt = ""
        self._system_prompt = ""
        if file_path.suffix == '.txt':
            return self._parse_txt_file(file_path)
        return self._parse_log_file(file_path)

    def _parse_txt_file(self, file_path: Path) -> Tuple[List[Turn], Dict[str, Any]]:
        """Parse .txt format with <invoke>/<function_results> XML tags."""
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()

        turns = []
        turn_id = 0

        # Extract prompt: text before the first invoke as the task prompt
        invoke_pattern = r'<(?:antml:)?invoke name="(\w+)">\s*(.*?)\s*</(?:antml:)?invoke>'
        result_pattern = r'<(?:antml:)?function_results>\s*(.*?)\s*</(?:antml:)?function_results>'

        invocations = list(re.finditer(invoke_pattern, content, re.DOTALL))

        # Extract prompt from preamble
        if invocations:
            preamble = content[:invocations[0].start()].strip()
            preamble = re.sub(r'</?(?:antml:)?function_calls>', '', preamble).strip()
            if preamble:
                self._prompt = preamble

        for i, invoke_match in enumerate(invocations):
            tool_name = invoke_match.group(1)
            tool_body = invoke_match.group(2)

            # Extract action based on tool name
            action = self._extract_action_from_invoke(tool_name, tool_body)
            if not action:
                continue

            # Get thought: text between previous result (or start) and this invoke
            if i == 0:
                thought_start = 0
            else:
                # Find end of previous function_results
                prev_result = re.search(result_pattern, content[invocations[i-1].end():invoke_match.start()], re.DOTALL)
                if prev_result:
                    thought_start = invocations[i-1].end() + prev_result.end()
                else:
                    thought_start = invocations[i-1].end()

            thought_text = content[thought_start:invoke_match.start()].strip()
            # Clean up: remove function_calls tags (both variants) and whitespace
            thought_text = re.sub(r'</?(?:antml:)?function_calls>', '', thought_text).strip()

            # Build the full response: thought text + invoke call
            response_raw = content[thought_start:invoke_match.end()].strip()
            response_raw = re.sub(r'</?(?:antml:)?function_calls>', '', response_raw).strip()

            # Build input: the previous observation (function_results content)
            turn_input = ""
            if i > 0:
                prev_result = re.search(result_pattern, content[invocations[i-1].end():invoke_match.start()], re.DOTALL)
                if prev_result:
                    turn_input = prev_result.group(1).strip()
            elif self._prompt:
                turn_input = self._prompt

            # Get observation: content of next <function_results> after this invoke
            observation = ""
            after_invoke = content[invoke_match.end():]
            result_match = re.search(result_pattern, after_invoke, re.DOTALL)
            if result_match:
                observation = result_match.group(1).strip()

            turn = Turn(
                turn_id=turn_id,
                input=turn_input,
                response=response_raw,
                thought=thought_text,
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
            'prompt': self._prompt,
            'system_prompt': self._system_prompt,
        }

    def _extract_action_from_invoke(self, tool_name: str, tool_body: str) -> str:
        """Extract action string from an <invoke> tag's body."""
        # Helper to find parameter values (handles both <parameter> and <parameter> variants)
        def get_param(name):
            m = re.search(r'<(?:antml:)?parameter name="%s">(.*?)</(?:antml:)?parameter>' % name, tool_body, re.DOTALL)
            return m.group(1).strip() if m else ''

        if tool_name == 'bash':
            cmd = get_param('command')
            return cmd if cmd else ''

        elif tool_name == 'str_replace_editor':
            cmd = get_param('command')
            path = get_param('path')
            if cmd:
                return f"{cmd} {path}".strip()
            return ''

        elif tool_name == 'think':
            return ''

        else:
            return f"{tool_name}: {tool_body}"

    def _parse_log_file(self, file_path: Path) -> Tuple[List[Turn], Dict[str, Any]]:
        """Parse .log format with ANSI THOUGHT/ACTION/OBSERVATION markers."""
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()

        # Remove ANSI color codes
        ansi_escape = re.compile(r'\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])')
        content = ansi_escape.sub('', content)
        content = re.sub(r'\[\d+m', '', content)

        turns = []
        turn_id = 0

        # Extract prompt from preamble (text before first THOUGHT:)
        preamble_match = re.search(r'^(.*?)(?=THOUGHT:)', content, re.DOTALL)
        if preamble_match:
            preamble = preamble_match.group(1).strip()
            if preamble:
                self._prompt = preamble

        # Split by THOUGHT: markers
        thought_pattern = r'THOUGHT:\s*(.*?)(?=ACTION\s*\(|ACTION:|$)'
        action_pattern = r'ACTION\s*\([^)]*\):\s*(.*?)(?=OBSERVATION:|THOUGHT:|$)'
        observation_pattern = r'OBSERVATION:\s*(.*?)(?=THOUGHT:|$)'

        thoughts = list(re.finditer(thought_pattern, content, re.DOTALL))
        actions = list(re.finditer(action_pattern, content, re.DOTALL))
        observations = list(re.finditer(observation_pattern, content, re.DOTALL))

        # Match each thought with the next action that appears after it
        action_idx = 0
        prev_observation = self._prompt
        for thought_match in thoughts:
            thought_text = thought_match.group(1).strip()

            # Find the first action that starts after this thought
            action_match = None
            while action_idx < len(actions):
                if actions[action_idx].start() >= thought_match.start():
                    action_match = actions[action_idx]
                    action_idx += 1
                    break
                action_idx += 1
            if not action_match:
                continue

            action_text = action_match.group(1).strip()

            # Parse action - it might be structured
            action_lines = action_text.split('\n')
            parsed_action = ""
            for line in action_lines:
                line = line.strip()
                if line.startswith('command:'):
                    parsed_action = line[8:].strip()
                    break
                elif line.startswith('path:'):
                    if parsed_action:
                        parsed_action += ' ' + line[5:].strip()
                    else:
                        parsed_action = 'view ' + line[5:].strip()
                    break

            if not parsed_action:
                parsed_action = action_text

            # Build the response: thought + action text
            response_raw = thought_text + '\n' + action_text

            # Find observation after action
            action_abs_end = action_match.end()
            obs_match = re.search(observation_pattern, content[action_abs_end:], re.DOTALL)

            observation = ""
            if obs_match:
                observation = obs_match.group(1).strip()

            if parsed_action:
                turn = Turn(
                    turn_id=turn_id,
                    input=prev_observation,
                    response=response_raw,
                    thought=thought_text,
                    action=parsed_action,
                    observation=observation,
                )
                turn.action_type = self.classifier.classify(parsed_action)
                turns.append(turn)
                turn_id += 1
                prev_observation = observation

        return turns, {
            'format_type': self.format_type,
            'exit_status': '',
            'patch': '',
            'prompt': self._prompt,
            'system_prompt': self._system_prompt,
        }

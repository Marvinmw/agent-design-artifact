"""
Parser for AgentScope agent format trajectories.

Handles: 20250206_agentscope

Format:
- _voting.json: trial results with model_patch and best_trial selection
- _trail_N.txt: agent chat logs with JSON tool_use arrays
  (str_replace_editor, execute_bash, section_complete)
"""

import json
import re
from pathlib import Path
from typing import List, Dict, Any, Tuple

from .base import BaseParser, Turn, ActionType


class AgentScopeParser(BaseParser):
    """Parser for AgentScope agent trajectory format."""

    format_type = "agentscope"

    COMPATIBLE_MODELS = ['agentscope']

    def can_parse(self, file_path: Path, data: Any = None) -> bool:
        """Check if file is AgentScope format."""
        if file_path.suffix == '.txt':
            if '_trail_' not in file_path.name:
                return False
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    content = f.read(30000)
                return ('str_replace_editor' in content or 'execute_bash' in content
                        or 'section_complete' in content or 'toolu_' in content)
            except Exception:
                return False

        if file_path.suffix != '.json':
            return False

        if '_voting.json' not in file_path.name:
            return False

        if data is None:
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
            except (json.JSONDecodeError, IOError):
                return False

        if isinstance(data, dict):
            # Find any numeric trial key (may be '0', '1', '2', '3')
            trial = self._find_best_trial(data)
            if trial is not None:
                return 'reward_model_input_messages' in trial or 'model_patch' in trial
        return False

    def parse_file(self, file_path: Path) -> Tuple[List[Turn], Dict[str, Any]]:
        """Parse AgentScope format trajectory file."""
        if file_path.suffix == '.txt':
            return self._parse_trail_file(file_path)

        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        turns = []
        turn_id = 0
        patch = ""
        prompt = ""
        system_prompt = ""

        if isinstance(data, dict):
            trial = self._find_best_trial(data)
            if isinstance(trial, dict):
                patch = trial.get('model_patch', '')
                # Extract prompt from reward_model_input_messages
                reward_msgs = trial.get('reward_model_input_messages', [])
                if isinstance(reward_msgs, list):
                    for msg in reward_msgs:
                        if isinstance(msg, dict):
                            if msg.get('role') == 'system' and not system_prompt:
                                system_prompt = msg.get('content', '')
                            elif msg.get('role') == 'user' and not prompt:
                                prompt = msg.get('content', '')
                if patch:
                    turn = Turn(
                        turn_id=turn_id,
                        thought='',
                        action='generate patch',
                        observation='',
                    )
                    turn.action_type = ActionType.MODIFICATION
                    turns.append(turn)
                    turn_id += 1

        return turns, {
            'format_type': self.format_type,
            'exit_status': '',
            'patch': patch,
            'prompt': prompt,
            'system_prompt': system_prompt,
        }

    def _parse_trail_file(self, file_path: Path) -> Tuple[List[Turn], Dict[str, Any]]:
        """Parse _trail_N.txt file by extracting JSON tool_use arrays.

        The trail file contains embedded JSON arrays of tool calls:
        [{"id": "...", "input": {...}, "name": "str_replace_editor", "type": "tool_use"}]

        Tool results follow as 'str_replace_editor: Running...' or
        'execute_bash: Running...' blocks.
        """
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
        except (IOError, UnicodeDecodeError):
            return [], {'format_type': self.format_type, 'exit_status': '', 'patch': '',
                        'prompt': '', 'system_prompt': ''}

        turns = []
        turn_id = 0

        # Extract system_prompt from the start of the trail file (role markers)
        system_prompt = ""
        system_match = re.search(r'^system:\s*(.*?)(?=\nuser:|\nSolverAgent:|\Z)', content, re.MULTILINE | re.DOTALL)
        if system_match:
            system_prompt = system_match.group(1).strip()

        # Extract initial user prompt
        prompt = ""
        user_match = re.search(r'^user:\s*(.*?)(?=\nSolverAgent:|\n\[\s*\n\s*\{|\Z)', content, re.MULTILINE | re.DOTALL)
        if user_match:
            prompt = user_match.group(1).strip()

        # Find JSON tool_use arrays: [{ "id": ... }] or [{ "type": ... }]
        tool_array_pattern = re.compile(r'\[\s*\n\s*\{\s*\n\s*"(?:id|type)"')
        matches = list(tool_array_pattern.finditer(content))

        # For each tool_use JSON array, also find its result
        # Results appear as "tool_name: Running 'tool_name' command..." blocks
        result_pattern = re.compile(
            r'^(?:str_replace_editor|execute_bash|section_complete):\s*(.*?)(?=\n\[\s*\n\s*\{|\nuser:\s*$|\nSolverAgent:\s*$|\Z)',
            re.MULTILINE | re.DOTALL
        )
        result_blocks = list(result_pattern.finditer(content))

        for mi, m in enumerate(matches):
            pos = m.start()

            # Parse the JSON array
            bracket_count = 0
            end_pos = pos
            for i, c in enumerate(content[pos:pos+10000]):
                if c == '[':
                    bracket_count += 1
                elif c == ']':
                    bracket_count -= 1
                if bracket_count == 0:
                    end_pos = pos + i + 1
                    break

            try:
                tool_calls = json.loads(content[pos:end_pos])
            except (json.JSONDecodeError, ValueError):
                continue

            if not isinstance(tool_calls, list):
                continue

            # Get agent thought text before the JSON array (full preceding text block)
            # Look back to previous result block or start of file
            thought_search_start = 0
            for rb in result_blocks:
                if rb.end() < pos:
                    thought_search_start = rb.end()
            thought_text = content[thought_search_start:pos].strip()
            # Take last paragraph
            paragraphs = thought_text.split('\n\n')
            thought = paragraphs[-1].strip() if paragraphs else ''
            # Clean thought: remove role markers
            thought = re.sub(r'^(?:user|SolverAgent|str_replace_editor):\s*', '', thought)

            # The full response is thought + tool calls JSON
            response = content[thought_search_start:end_pos].strip()

            # Find observation (result text after the JSON array)
            obs = ''
            for rb in result_blocks:
                if rb.start() > end_pos:
                    obs = rb.group(1).strip()
                    break

            # Create a turn for each tool call
            for tc in tool_calls:
                if not isinstance(tc, dict):
                    continue
                tool_name = tc.get('name', '')
                tool_input = tc.get('input', {})

                if not tool_name or tool_name in ('section_complete', 'section_restart'):
                    continue

                action = self._format_tool_action(tool_name, tool_input)
                if not action:
                    continue

                turn = Turn(
                    turn_id=turn_id,
                    input=obs if turn_id > 0 else prompt,  # Previous obs is next input
                    response=response,
                    thought=thought,
                    action=action,
                    observation=obs,
                )
                turn.action_type = self.classifier.classify(action)
                turns.append(turn)
                turn_id += 1
                thought = ''    # Only first tool in array gets the thought
                obs = ''        # Only first tool in array gets the observation
                response = ''   # Only first tool in array gets the response

        return turns, {
            'format_type': self.format_type,
            'exit_status': '',
            'patch': '',
            'prompt': prompt,
            'system_prompt': system_prompt,
        }

    @staticmethod
    def _find_best_trial(data: Dict) -> Any:
        """Find the best trial from a voting JSON dict.

        Tries best_trial_by_reward_model first, then falls back to first
        available numeric key. Handles both 0-indexed and 1-indexed trials.
        """
        best_key = data.get('best_trial_by_reward_model')
        if best_key is not None and str(best_key) in data:
            trial = data[str(best_key)]
            if isinstance(trial, dict):
                return trial

        # Fall back to first available numeric key
        numeric_keys = sorted(k for k in data if k.isdigit())
        for k in numeric_keys:
            if isinstance(data[k], dict):
                return data[k]
        return None

    def _format_tool_action(self, tool_name: str, tool_input: Any) -> str:
        """Format tool_use into classifiable action string."""
        if not isinstance(tool_input, dict):
            return tool_name

        if tool_name == 'execute_bash':
            return tool_input.get('command', 'bash')

        if tool_name == 'view_changes':
            return 'git diff'

        if tool_name == 'str_replace_editor':
            cmd = tool_input.get('command', '')
            path = tool_input.get('path', '')
            if cmd == 'view':
                return f"cat {path}" if path else 'cat'
            elif cmd == 'create':
                return f"create {path}" if path else 'create_file'
            elif cmd == 'str_replace':
                return f"str_replace {path}" if path else 'str_replace'
            elif cmd == 'insert':
                return f"insert {path}" if path else 'insert'
            return f"{cmd} {path}" if path else cmd or tool_name

        return tool_name

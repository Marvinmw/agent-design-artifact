"""
Parser for JoyCode agent format trajectories.

Handles: 20250915_JoyCode

Format: Subdirectory with completed_trajectory.json containing:
{instance_id, test_generation, diff_generation, test_validation, final_result}
The diff_generation.agent_trajectory_content contains the agent's conversation
with ----- NEW TURN ----- markers and Calling tool [...] with input: blocks.
"""

import json
import re
from pathlib import Path
from typing import List, Dict, Any, Tuple

from .base import BaseParser, Turn, ActionType


class JoyCodeParser(BaseParser):
    """Parser for JoyCode agent trajectory format."""

    format_type = "joycode"

    COMPATIBLE_MODELS = ['JoyCode']

    def can_parse(self, file_path: Path, data: Any = None) -> bool:
        """Check if this is JoyCode format."""
        if file_path.is_dir():
            traj_file = file_path / 'completed_trajectory.json'
            if traj_file.exists():
                try:
                    with open(traj_file, encoding='utf-8', errors='replace') as f:
                        data = json.load(f)
                    return ('diff_generation' in data and
                            'agent_trajectory_content' in data.get('diff_generation', {}))
                except Exception:
                    pass
        return False

    def parse_directory(self, dir_path: Path) -> Tuple[List[Turn], Dict[str, Any]]:
        """Parse JoyCode directory structure."""
        traj_file = dir_path / 'completed_trajectory.json'

        if not traj_file.exists():
            return [], {'format_type': self.format_type, 'prompt': '', 'system_prompt': ''}

        with open(traj_file, encoding='utf-8', errors='replace') as f:
            data = json.load(f)

        return self._parse_trajectory_content(data)

    def parse_file(self, file_path: Path) -> Tuple[List[Turn], Dict[str, Any]]:
        """Parse JoyCode file or directory."""
        if file_path.is_dir():
            return self.parse_directory(file_path)

        if file_path.name == 'completed_trajectory.json':
            with open(file_path, encoding='utf-8', errors='replace') as f:
                data = json.load(f)
            return self._parse_trajectory_content(data)

        return [], {'format_type': self.format_type, 'prompt': '', 'system_prompt': ''}

    def _parse_trajectory_content(self, data: Dict) -> Tuple[List[Turn], Dict[str, Any]]:
        """Parse the trajectory content from JoyCode format."""
        turns = []
        turn_id = 0

        diff_gen = data.get('diff_generation', {})
        content = diff_gen.get('agent_trajectory_content', '')
        exit_status = ''

        # Extract prompt and system_prompt
        prompt = data.get('instance_id', '')
        system_prompt = ''
        # JoyCode may store the issue in test_generation or at top level
        test_gen = data.get('test_generation', {})
        if isinstance(test_gen, dict):
            prompt = test_gen.get('problem_statement', prompt)
            system_prompt = test_gen.get('system_prompt', '')
        if not prompt:
            prompt = diff_gen.get('problem_statement', diff_gen.get('prompt', ''))
        if not system_prompt:
            system_prompt = diff_gen.get('system_prompt', '')

        if not content:
            return turns, {'format_type': self.format_type, 'prompt': prompt, 'system_prompt': system_prompt}

        # Split into turns at ----- NEW TURN ----- markers
        turn_blocks = re.split(r'-{5,}\s*NEW TURN\s*-{5,}', content)

        prev_obs = ''
        for block in turn_blocks:
            if not block.strip():
                continue

            # Find "Calling tool [tool_name] with input:" patterns
            tool_pattern = re.compile(
                r'Calling tool\s+\[?(\w+)\]?\s+with input:\s*\n(.*?)(?=Tool output:|Calling tool|$)',
                re.DOTALL
            )
            tool_matches = list(tool_pattern.finditer(block))

            for tm in tool_matches:
                tool_name = tm.group(1)
                params_text = tm.group(2).strip()

                # Skip sequential_thinking and complete tools
                if tool_name in ('sequential_thinking', 'complete'):
                    continue

                # Parse parameters
                params = self._parse_params(params_text)
                action = self._format_action(tool_name, params)

                if not action:
                    continue

                # Get thought from text before this tool call
                thought_text = block[:tm.start()].strip()
                # Take last paragraph
                paragraphs = thought_text.split('\n\n')
                thought = paragraphs[-1].strip() if paragraphs else ''

                # The full response for this turn is the block text up to and including the tool call
                response = block[:tm.end()].strip()

                # Get observation from Tool output:
                obs = ''
                obs_match = re.search(
                    r'Tool output:\s*\n(.*?)(?=Calling tool|$)',
                    block[tm.end():],
                    re.DOTALL
                )
                if obs_match:
                    obs = obs_match.group(1).strip()

                turn = Turn(
                    turn_id=turn_id,
                    input=prev_obs if prev_obs else prompt,
                    response=response,
                    thought=thought,
                    action=action,
                    observation=obs,
                )
                turn.action_type = self.classifier.classify(action)
                turns.append(turn)
                turn_id += 1
                prev_obs = obs

        # Extract patch from final_result
        final_result = data.get('final_result', {})
        patch = (
            final_result.get('patch', '') or
            final_result.get('git_patch', '') or
            final_result.get('model_patch', '') or
            diff_gen.get('patch', '') or
            diff_gen.get('git_patch', '')
        )
        if patch or diff_gen.get('success') is True:
            exit_status = 'submitted'
        elif diff_gen.get('success') is False:
            exit_status = 'error'

        return turns, {
            'format_type': self.format_type,
            'exit_status': exit_status,
            'patch': patch,
            'prompt': prompt,
            'system_prompt': system_prompt,
        }

    def _parse_params(self, params_text: str) -> Dict[str, str]:
        """Parse '- key: value' parameter lines."""
        params = {}
        for line in params_text.split('\n'):
            line = line.strip()
            m = re.match(r'^-\s*(\w+):\s*(.*)', line)
            if m:
                params[m.group(1)] = m.group(2).strip()
        return params

    def _format_action(self, tool_name: str, params: Dict[str, str]) -> str:
        """Format tool call into classifiable action string."""
        if tool_name == 'bash':
            return params.get('command', 'bash')

        if tool_name == 'str_replace_editor':
            cmd = params.get('command', '')
            path = params.get('path', '')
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

"""
Parser for Lingxi .traj format trajectories.

Handles: 20250720_Lingxi-v1.5_claude-4-sonnet-20250514, 20251014_Lingxi_kimi_k2

Format: Plain text .traj files with step-based structure using ### markers.
"""

import re
from pathlib import Path
from typing import List, Dict, Any, Tuple

from .base import BaseParser, Turn, ActionType


class LingxiTrajParser(BaseParser):
    """Parser for Lingxi .traj text format."""

    format_type = "lingxi_traj"

    COMPATIBLE_MODELS = ['Lingxi']

    def can_parse(self, file_path: Path, data: Any = None) -> bool:
        """Check if file is Lingxi traj format."""
        if file_path.suffix != '.traj':
            return False

        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read(20000)

            # Lingxi traj format has specific markers
            has_thinking = '### 🤔 Thinking' in content or '### Thinking' in content
            has_action = '### 🎯 Action' in content or '### Action' in content
            has_step = '## Step' in content
            has_solver_wrapper = '<problem_solver' in content or '</problem_solver' in content

            # Should NOT be JSON
            is_not_json = not content.strip().startswith('{') and not content.strip().startswith('[')

            return (has_thinking or has_action or has_step or has_solver_wrapper) and is_not_json
        except Exception:
            return False

    def parse_file(self, file_path: Path) -> Tuple[List[Turn], Dict[str, Any]]:
        """Parse Lingxi traj format file."""
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()

        turns = []
        turn_id = 0

        # Extract prompt and system_prompt from preamble (text before first ## Step)
        prompt = ""
        system_prompt = ""
        preamble_match = re.search(r'^(.*?)(?=## Step)', content, re.DOTALL)
        if preamble_match:
            preamble = preamble_match.group(1).strip()
            if preamble:
                prompt = preamble

        # Split by step markers
        step_pattern = r'## Step (\d+)'
        steps = re.split(step_pattern, content)

        prev_observation = ""

        # Process each step (skip first part before Step 1)
        i = 1
        while i < len(steps):
            step_num = steps[i] if i < len(steps) else ''
            step_content = steps[i + 1] if i + 1 < len(steps) else ''
            i += 2

            # Extract thinking
            thinking_match = re.search(r'### 🤔 Thinking\s*(.*?)(?=###|$)', step_content, re.DOTALL)
            if not thinking_match:
                thinking_match = re.search(r'### Thinking\s*(.*?)(?=###|$)', step_content, re.DOTALL)

            thought = ""
            if thinking_match:
                thought = thinking_match.group(1).strip()

            # Extract action
            action_match = re.search(r'### 🎯 Action\s*(.*?)(?=##|$)', step_content, re.DOTALL)
            if not action_match:
                action_match = re.search(r'### Action\s*(.*?)(?=##|$)', step_content, re.DOTALL)

            action = ""
            action_raw = ""
            if action_match:
                action_text = action_match.group(1).strip()
                action_raw = action_text

                # Parse the action - usually in format: action_name({'key': 'value'})
                func_match = re.match(r'(\w+)\s*\(\s*\{', action_text)
                if func_match:
                    func_name = func_match.group(1)
                    # Extract the arguments
                    args_match = re.search(r'\{([^}]+)\}', action_text)
                    if args_match:
                        args = args_match.group(1)
                        # Extract key values
                        if 'dir_path' in args or 'directory' in args:
                            path_match = re.search(r"['\"]([^'\"]+)['\"]", args)
                            if path_match:
                                action = f"{func_name} {path_match.group(1)}"
                            else:
                                action = func_name
                        elif 'file_name' in args or 'file_path' in args:
                            path_match = re.search(r"['\"]([^'\"]+)['\"]", args)
                            if path_match:
                                action = f"{func_name} {path_match.group(1)}"
                            else:
                                action = func_name
                        elif 'command' in args:
                            cmd_match = re.search(r"command['\"]?\s*:\s*['\"]([^'\"]+)", args)
                            if cmd_match:
                                action = cmd_match.group(1)
                            else:
                                action = func_name
                        else:
                            action = func_name
                    else:
                        action = func_name
                else:
                    action = action_text

            # Extract observation (usually after action)
            obs_match = re.search(r'### 👁️ Observation\s*(.*?)(?=##|$)', step_content, re.DOTALL)
            if not obs_match:
                obs_match = re.search(r'### Observation\s*(.*?)(?=##|$)', step_content, re.DOTALL)

            observation = ""
            if obs_match:
                observation = obs_match.group(1).strip()

            # Build response: thinking + action raw text
            response_raw = ''
            if thought:
                response_raw = thought
            if action_raw:
                response_raw = (response_raw + '\n' + action_raw).strip()

            if action:
                turn = Turn(
                    turn_id=turn_id,
                    input=prev_observation,
                    response=response_raw,
                    thought=thought,
                    action=action,
                    observation=observation,
                )
                turn.action_type = self.classifier.classify(action)
                turns.append(turn)
                turn_id += 1
                prev_observation = observation

        return turns, {
            'format_type': self.format_type,
            'exit_status': '',
            'patch': '',
            'prompt': prompt,
            'system_prompt': system_prompt,
        }

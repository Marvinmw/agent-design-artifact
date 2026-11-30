"""
Parser for DeepSWERL R2E-Agent format trajectories.

Handles: 20250629_deepswerl_r2eagent, 20250629_deepswerl_r2eagent_tts

Format: .txt files with Step-based structure:
    ====...====
    Step N:

    Thought:
    <think>...</think>
    Action:
    <function=tool_name>
      <parameter=param_name>value</parameter>
    </function>
    Observation:
    Execution output of [tool_name]:
    ...
    ====...====
    Step N+1:
    ...
"""

import re
from pathlib import Path
from typing import List, Dict, Any, Tuple

from .base import BaseParser, Turn, ActionType


class DeepSWERLParser(BaseParser):
    """Parser for DeepSWERL R2E-Agent trajectory format."""

    format_type = "deepswerl"

    COMPATIBLE_MODELS = ['deepswerl', 'r2eagent']

    def can_parse(self, file_path: Path, data: Any = None) -> bool:
        """Check if file is DeepSWERL format."""
        if file_path.suffix != '.txt':
            return False

        try:
            with open(file_path, 'r', encoding='utf-8', errors='replace') as f:
                content = f.read(3000)
            # DeepSWERL has: Step 0/1, <function=...>, Execution output of [...]
            has_steps = bool(re.search(r'^Step \d+:', content, re.MULTILINE))
            has_functions = '<function=' in content
            has_execution = 'Execution output of [' in content
            return has_steps and (has_functions or has_execution)
        except IOError:
            return False

    def parse_file(self, file_path: Path) -> Tuple[List[Turn], Dict[str, Any]]:
        """Parse DeepSWERL trajectory file."""
        try:
            with open(file_path, 'r', encoding='utf-8', errors='replace') as f:
                content = f.read()
        except IOError:
            return [], {'format_type': self.format_type}

        turns = []

        # Split by step boundaries
        # Steps are separated by "====...====\nStep N:"
        step_pattern = re.compile(
            r'={10,}\s*\nStep (\d+):\s*\n(.*?)(?=={10,}\s*\nStep \d+:|$)',
            re.DOTALL
        )

        for match in step_pattern.finditer(content):
            step_num = int(match.group(1))
            step_content = match.group(2)

            # Extract thought (may be in <think> tags or plain text)
            thought = ""
            think_match = re.search(r'<think>(.*?)</think>', step_content, re.DOTALL)
            if think_match:
                thought = think_match.group(1).strip()[:2000]
            else:
                thought_match = re.search(r'Thought:\s*\n(.*?)(?=Action:|$)', step_content, re.DOTALL)
                if thought_match:
                    thought = thought_match.group(1).strip()[:2000]

            # Extract action (function call)
            action = ""
            func_match = re.search(r'<function=(\w+)>(.*?)</function>', step_content, re.DOTALL)
            if func_match:
                func_name = func_match.group(1)
                params_text = func_match.group(2)

                # Extract parameters
                params = {}
                for pm in re.finditer(r'<parameter=(\w+)>(.*?)</parameter>', params_text, re.DOTALL):
                    params[pm.group(1)] = pm.group(2).strip()

                # Build action string
                if func_name == 'execute_bash':
                    action = params.get('command', func_name)
                elif func_name == 'file_editor':
                    cmd = params.get('command', 'view')
                    path = params.get('path', '')
                    action = f"{cmd} {path}".strip()
                elif func_name == 'search':
                    term = params.get('search_term', '')
                    path = params.get('path', '')
                    action = f"search '{term}' {path}".strip()
                else:
                    action = f"{func_name} {' '.join(f'{k}={v[:50]}' for k, v in params.items())}".strip()
            else:
                # Try plain text action
                action_match = re.search(r'Action:\s*\n(.*?)(?=Observation:|$)', step_content, re.DOTALL)
                if action_match:
                    action = action_match.group(1).strip()[:500]

            # Extract observation
            observation = ""
            obs_match = re.search(r'Observation:\s*\n(.*?)$', step_content, re.DOTALL)
            if obs_match:
                observation = obs_match.group(1).strip()[:3000]

            if not action:
                continue

            # Classify action type
            action_type = self._classify_action(action, func_match.group(1) if func_match else "")

            turn = Turn(
                turn_id=step_num,
                thought=thought,
                action=action,
                observation=observation,
                response=step_content[:3000],
            )
            turn.action_type = action_type
            turns.append(turn)

        # Extract patch
        patch = ""
        diff_match = re.search(r'diff --git.*?(?=\n={10,}|\Z)', content, re.DOTALL)
        if diff_match:
            patch = diff_match.group(0)

        return turns, {
            'format_type': self.format_type,
            'exit_status': 'submitted' if patch else '',
            'patch': patch,
            'prompt': '',
            'system_prompt': '',
        }

    def _classify_action(self, action: str, func_name: str) -> ActionType:
        """Classify action type based on function name and action content."""
        if func_name == 'execute_bash':
            return self.classifier.classify(action)
        elif func_name == 'file_editor':
            if any(cmd in action for cmd in ['str_replace', 'insert', 'create']):
                return ActionType.MODIFICATION
            return ActionType.EXPLORATION
        elif func_name == 'search':
            return ActionType.EXPLORATION
        else:
            return self.classifier.classify(action)

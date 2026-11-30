"""
Parser for SWE-Exp format trajectories.

Handles: 20250806_SWE-Exp_DeepSeek-V3

Format: List with first item being problem_statement, rest are nodes with:
- node_id, comprehension experience, instructor, assistant, observation, value_function

The 'assistant' field is a JSON string like:
{
  "thoughts": "...",
  "files": [{"file_path": "...", "span_ids": [...]}]
}
or
{
  "thoughts": "...",
  "action": "...",
  "command": "..."
}
"""

import json
import re
from pathlib import Path
from typing import List, Dict, Any, Tuple

from .base import BaseParser, Turn, ActionType


class SWEExpParser(BaseParser):
    """Parser for SWE-Exp trajectory format."""

    format_type = "sweexp"

    COMPATIBLE_MODELS = ['SWE-Exp']

    def can_parse(self, file_path: Path, data: Any = None) -> bool:
        """Check if file is SWE-Exp format."""
        if file_path.suffix != '.json':
            return False

        if data is None:
            try:
                with open(file_path, encoding='utf-8', errors='replace') as f:
                    data = json.load(f)
            except (json.JSONDecodeError, IOError):
                return False

        # SWE-Exp is a list with problem_statement in first item
        if not isinstance(data, list) or len(data) < 2:
            return False

        first_item = data[0]
        if isinstance(first_item, dict) and 'problem_statement' in first_item:
            # Check second item has SWE-Exp specific keys
            if len(data) > 1 and isinstance(data[1], dict):
                return 'instructor' in data[1] or 'comprehension experience' in data[1]

        return False

    def parse_file(self, file_path: Path) -> Tuple[List[Turn], Dict[str, Any]]:
        """Parse SWE-Exp format trajectory file."""
        with open(file_path, encoding='utf-8', errors='replace') as f:
            data = json.load(f)

        turns = []
        turn_id = 0

        # Extract prompt from first item (problem statement)
        prompt = ""
        system_prompt = ""
        if data and isinstance(data[0], dict):
            prompt = data[0].get('problem_statement', '')

        prev_observation = ""

        # Skip first item (problem statement)
        for node in data[1:]:
            if not isinstance(node, dict):
                continue

            # Extract action from assistant field (JSON string)
            assistant_raw = node.get('assistant', '')
            observation = node.get('observation', '')
            instructor = node.get('instructor', '')

            # Parse the assistant JSON
            thought, action = self._parse_assistant_field(assistant_raw)

            # If no thought from assistant, use instructor reasoning
            if not thought and isinstance(instructor, dict):
                thought = instructor.get('reasoning', '')
            elif not thought and isinstance(instructor, str):
                thought = instructor

            # If no action found, this is a reasoning-only step — skip it
            if not action:
                continue

            # Build input from instructor (the prompt for this step)
            turn_input = ""
            if isinstance(instructor, dict):
                turn_input = instructor.get('instruction', '') or instructor.get('query', '') or str(instructor)
            elif isinstance(instructor, str):
                turn_input = instructor
            if not turn_input:
                turn_input = prev_observation

            # Build response from the raw assistant field
            response_raw = str(assistant_raw) if assistant_raw else ''

            turn = Turn(
                turn_id=turn_id,
                input=turn_input,
                response=response_raw,
                thought=thought,
                action=action,
                observation=str(observation) if observation else '',
            )
            turn.action_type = self.classifier.classify(action)
            turns.append(turn)
            turn_id += 1
            prev_observation = str(observation) if observation else ''

        return turns, {
            'format_type': self.format_type,
            'exit_status': '',
            'patch': '',
            'prompt': prompt,
            'system_prompt': system_prompt,
        }

    def _parse_assistant_field(self, assistant_raw) -> Tuple[str, str]:
        """Parse the assistant field which is typically a JSON string."""
        thought = ""
        action = ""

        if not assistant_raw:
            return thought, action

        # Try to parse as JSON
        assistant_str = str(assistant_raw).strip()
        try:
            obj = json.loads(assistant_str)
        except (json.JSONDecodeError, TypeError):
            # Not JSON — try to extract from the raw string
            thought_match = re.search(r'"thoughts"\s*:\s*"((?:[^"\\]|\\.)*)"', assistant_str)
            if thought_match:
                thought = thought_match.group(1)

            # Try to find action/command
            cmd_match = re.search(r'"command"\s*:\s*"((?:[^"\\]|\\.)*)"', assistant_str)
            if cmd_match:
                action = cmd_match.group(1)
            else:
                action_match = re.search(r'"action"\s*:\s*"((?:[^"\\]|\\.)*)"', assistant_str)
                if action_match:
                    action = action_match.group(1)

            # If still no action, try extracting file paths (exploration)
            if not action:
                file_match = re.search(r'"file_path"\s*:\s*"((?:[^"\\]|\\.)*)"', assistant_str)
                if file_match:
                    action = f"view {file_match.group(1)}"

            return thought, action

        if not isinstance(obj, dict):
            return thought, str(obj)

        # Extract thought
        thought = obj.get('thoughts', '')

        # Extract action — multiple possible fields
        # Values can be strings or nested dicts (recurse into nested dicts)
        if 'command' in obj:
            action = obj['command']
            if isinstance(action, dict):
                # Nested dict: try extracting command/action recursively
                action = action.get('command', action.get('action', ''))
                if isinstance(action, dict):
                    action = str(action)
        elif 'action' in obj:
            action = obj['action']
            action_type = obj.get('action_type', '')
            if isinstance(action, dict):
                # Nested action dict: extract inner command or thoughts
                inner_cmd = action.get('command', action.get('action', ''))
                if inner_cmd and isinstance(inner_cmd, str):
                    action = inner_cmd
                elif action_type:
                    # Use action_type + action dict fields to build action string
                    # (FindClass, FindFunction, FindCodeSnippet, SemanticSearch)
                    inner_thought = action.get('thoughts', '')
                    if inner_thought and not thought:
                        thought = inner_thought
                    target = (action.get('class_name', '')
                              or action.get('function_name', '')
                              or action.get('code_snippet', '')
                              or action.get('query', ''))
                    file_pat = action.get('file_pattern', '')
                    if target or file_pat:
                        action = f"search_{action_type} {target} {file_pat}".strip()
                    else:
                        action = action_type
                else:
                    # Fall back to thoughts + file info
                    inner_thought = action.get('thoughts', '')
                    files = action.get('files', [])
                    if files and isinstance(files, list):
                        paths = [f.get('file_path', '') for f in files if isinstance(f, dict)]
                        action = f"view {' '.join(p for p in paths if p)}"
                        if inner_thought and not thought:
                            thought = inner_thought
                    elif inner_thought:
                        thought = inner_thought
                        action = ''  # No real action, just reasoning
        elif 'files' in obj and isinstance(obj['files'], list):
            # File viewing action
            files = obj['files']
            if files:
                paths = [f.get('file_path', '') for f in files if isinstance(f, dict)]
                action = f"view {' '.join(p for p in paths if p)}"
        elif 'file_path' in obj:
            action = f"view {obj['file_path']}"
        elif 'patch' in obj:
            action = 'str_replace'
        elif 'path' in obj and ('old_str' in obj or 'new_str' in obj):
            # str_replace-style edit: {path, old_str, new_str}
            action = f"str_replace {obj['path']}"
        elif 'search_query' in obj:
            action = f"search {obj['search_query']}"

        return thought, action

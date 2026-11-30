"""
Parser for multi-stage agent formats with numbered JSON files.

Handles: 20250410_cortexa, 20250516_cortexa_o3, and similar formats

Format: Subdirectories with numbered JSON files like:
- 0_file_retrieval.json
- 1_direct_prompt.json
- 2_localization_agent.json
- 3_patch_generation.json
"""

import json
import re
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional

from .base import BaseParser, Turn, ActionType


class MultiStageParser(BaseParser):
    """Parser for multi-stage agent trajectory format."""

    format_type = "multistage"

    COMPATIBLE_MODELS = ['cortexa', 'patchpilot']

    # Stage name to action type mapping
    STAGE_ACTIONS = {
        'file_retrieval': 'search files',
        'direct_prompt': 'analyze',
        'localization_agent': 'localize code',
        'patch_generation': 'generate patch',
        'llm_judge': 'evaluate',
        'code_retrieval': 'retrieve code',
        'bug_localization': 'localize bug',
    }

    def can_parse(self, file_path: Path, data: Any = None) -> bool:
        """Check if this is a multi-stage format directory."""
        if not file_path.is_dir():
            return False

        # Check for numbered JSON files
        json_files = list(file_path.glob('*.json'))
        if not json_files:
            return False

        # Look for numbered pattern like 0_*, 1_*, etc.
        numbered_files = [f for f in json_files if re.match(r'^\d+_', f.name)]
        return len(numbered_files) >= 2

    def parse_directory(self, dir_path: Path) -> Tuple[List[Turn], Dict[str, Any]]:
        """Parse multi-stage directory structure."""
        turns = []
        turn_id = 0

        # Find and sort numbered JSON files
        json_files = list(dir_path.glob('*.json'))
        numbered_files = []
        for f in json_files:
            m = re.match(r'^(\d+)_', f.name)
            if m:
                numbered_files.append((f, int(m.group(1))))
        numbered_files.sort(key=lambda x: x[1])

        # Extract prompt and system_prompt from the first stage file(s)
        prompt = ""
        system_prompt = ""

        for file_path, stage_num in numbered_files:
            try:
                with open(file_path, encoding='utf-8', errors='replace') as f:
                    data = json.load(f)
            except (json.JSONDecodeError, IOError):
                continue

            # Extract stage name from filename
            stage_name = re.sub(r'^\d+_', '', file_path.stem)

            # Determine action from stage name
            action = self.STAGE_ACTIONS.get(stage_name, stage_name)

            # Try to extract prompt/system_prompt from data
            if isinstance(data, dict):
                if not system_prompt and 'system_prompt' in data:
                    system_prompt = str(data['system_prompt'])
                if not prompt:
                    for key in ('prompt', 'instruction', 'query', 'user_prompt', 'problem_statement'):
                        if key in data and data[key]:
                            prompt = str(data[key])
                            break

            # Extract thought, action, observation from data
            thought, observation = self._extract_from_stage_data(data, stage_name)

            # Build input from the stage's prompt/instruction fields
            stage_input = ""
            if isinstance(data, dict):
                for key in ('prompt', 'instruction', 'query', 'user_prompt'):
                    if key in data and isinstance(data[key], str):
                        stage_input = data[key]
                        break

            # Build response from the stage's response/output fields
            stage_response = ""
            if isinstance(data, dict):
                for key in ('response', 'output', 'result', 'answer', 'completion'):
                    if key in data:
                        val = data[key]
                        if isinstance(val, str):
                            stage_response = val
                        elif isinstance(val, list):
                            stage_response = '\n'.join(str(v) for v in val[:10])
                        else:
                            stage_response = str(val)
                        break

            if thought or observation:
                turn = Turn(
                    turn_id=turn_id,
                    input=stage_input,
                    response=stage_response,
                    thought=thought,
                    action=action,
                    observation=observation,
                    agent_phase=stage_name,
                )
                turn.action_type = self.classifier.classify(action)
                turns.append(turn)
                turn_id += 1

        return turns, {
            'format_type': self.format_type,
            'exit_status': '',
            'patch': '',
            'prompt': prompt,
            'system_prompt': system_prompt,
        }

    def _extract_from_stage_data(self, data: Dict, stage_name: str) -> Tuple[str, str]:
        """Extract thought and observation from stage data."""
        thought = ""
        observation = ""

        if not isinstance(data, dict):
            return thought, str(data)

        # Common patterns in multi-stage formats
        # Look for prompts/instructions as thought
        for key in ['system_prompt', 'prompt', 'instruction', 'query', 'user_prompt']:
            if key in data:
                value = data[key]
                if isinstance(value, str):
                    thought = value
                    break

        # Look for response/output as observation
        for key in ['response', 'output', 'result', 'answer', 'completion']:
            if key in data:
                value = data[key]
                if isinstance(value, str):
                    observation = value
                elif isinstance(value, list):
                    observation = '\n'.join(str(v) for v in value[:10])
                else:
                    observation = str(value)
                break

        # Handle nested structures (like NV-EmbedCode)
        if not thought and not observation:
            for key, value in data.items():
                if isinstance(value, dict):
                    nested_thought, nested_obs = self._extract_from_stage_data(value, stage_name)
                    if nested_thought:
                        thought = nested_thought
                    if nested_obs:
                        observation = nested_obs
                    if thought or observation:
                        break

        return thought, observation

    def parse_file(self, file_path: Path) -> Tuple[List[Turn], Dict[str, Any]]:
        """Parse - delegates to parse_directory."""
        if file_path.is_dir():
            return self.parse_directory(file_path)
        return [], {'format_type': self.format_type}

"""
Parser for SWE-agent subdirectory format trajectories.

Handles: 20250522_sweagent_claude-4-sonnet-20250514, 20250725_sweagent_devstral_small_2507

Format: Subdirectories containing .traj, .traj.json, .patch, .pred, .config.yaml, or .info.log files.
"""

import json
import re
from pathlib import Path
from typing import List, Dict, Any, Tuple

from .base import BaseParser, Turn, ActionType


class SWEAgentSubdirParser(BaseParser):
    """Parser for SWE-agent subdirectory trajectory format."""

    format_type = "sweagent_subdir"

    COMPATIBLE_MODELS = ['sweagent']

    def can_parse(self, file_path: Path, data: Any = None) -> bool:
        """Check if directory contains SWE-agent format."""
        if not file_path.is_dir():
            return False

        # Look for .traj/.traj.json file or .info.log file
        traj_files = list(file_path.glob('*.traj'))
        traj_json_files = list(file_path.glob('*.traj.json'))
        info_files = list(file_path.glob('*.info.log'))

        return len(traj_files) > 0 or len(traj_json_files) > 0 or len(info_files) > 0

    def parse_directory(self, dir_path: Path) -> Tuple[List[Turn], Dict[str, Any]]:
        """Parse SWE-agent subdirectory format."""
        turns = []
        patch = ""
        prompt = ""
        system_prompt = ""

        # Try .traj/.traj.json file first (standard SWE-agent format)
        traj_files = list(dir_path.glob('*.traj'))
        if not traj_files:
            traj_files = list(dir_path.glob('*.traj.json'))
        if traj_files:
            traj_file = traj_files[0]
            try:
                with open(traj_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)

                if isinstance(data, dict):
                    # Standard SWE-agent traj format
                    history = data.get('history')
                    if not history:
                        history = data.get('trajectory')
                    if not history:
                        history = data.get('messages')
                    if isinstance(history, list):
                        turns = self._parse_history(history)

                    patch = data.get('patch', data.get('model_patch', ''))

                    # Extract prompt and system_prompt
                    prompt = data.get('prompt', data.get('issue', ''))
                    system_prompt = data.get('system_prompt', data.get('system', ''))

                    raw_history = data.get('history', data.get('messages', []))
                    if isinstance(raw_history, list):
                        for entry in raw_history:
                            if not isinstance(entry, dict):
                                continue
                            role = entry.get('role', '')
                            if role == 'system' and not system_prompt:
                                system_prompt = self._normalize_content(entry.get('content', ''))
                            elif role == 'user' and not prompt:
                                prompt = self._normalize_content(entry.get('content', ''))
                                break
                    # Fallback: first turn's query field
                    if not prompt:
                        trajectory = data.get('trajectory', [])
                        if isinstance(trajectory, list) and trajectory:
                            query = trajectory[0].get('query', '')
                            if isinstance(query, str) and query:
                                prompt = query

            except (json.JSONDecodeError, IOError):
                pass

        # Try .info.log file if no turns from .traj
        if not turns:
            info_files = list(dir_path.glob('*.info.log'))
            if info_files:
                turns = self._parse_info_log(info_files[0])
                if (not prompt) or (not system_prompt):
                    info_prompt, info_system = self._extract_info_log_prompts(info_files[0])
                    if not prompt:
                        prompt = info_prompt
                    if not system_prompt:
                        system_prompt = info_system

        # Try to get patch from .patch file
        if not patch:
            patch_files = list(dir_path.glob('*.patch'))
            if patch_files:
                try:
                    with open(patch_files[0], 'r', encoding='utf-8') as f:
                        patch = f.read()
                except (IOError, UnicodeDecodeError):
                    pass

        return turns, {
            'format_type': self.format_type,
            'exit_status': '',
            'patch': patch,
            'prompt': prompt,
            'system_prompt': system_prompt,
        }

    @staticmethod
    def _normalize_content(content) -> str:
        """Normalize content field to string."""
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, dict):
                    parts.append(item.get('text', ''))
                elif isinstance(item, str):
                    parts.append(item)
            return '\n'.join(parts)
        return str(content) if content else ''

    def _parse_history(self, history: List) -> List[Turn]:
        """Parse SWE-agent history format."""
        turns = []
        turn_id = 0
        pending_obs = ""
        pending_input = ""

        for entry in history:
            if not isinstance(entry, dict):
                continue

            role = entry.get('role', '')
            content = self._normalize_content(entry.get('content', ''))
            action = entry.get('action', '')
            observation = entry.get('observation', '')

            if role in ('user', 'environment', 'tool'):
                new_obs = content if content else ''
                if pending_obs and new_obs:
                    pending_obs = pending_obs + '\n' + new_obs
                elif new_obs:
                    pending_obs = new_obs
                pending_input = content
                continue

            if role == 'assistant' or action:
                thought = self._extract_entry_thought(entry)
                act = self._extract_entry_action(entry)
                response = content

                if content and not act:
                    extracted_thought, act = self._extract_thought_action(content)
                    if not thought:
                        thought = extracted_thought

                if act:
                    turn = Turn(
                        turn_id=turn_id,
                        input=pending_input,
                        response=response,
                        thought=thought,
                        action=act,
                        observation=pending_obs or (observation if observation else ''),
                    )
                    turn.action_type = self.classifier.classify(act)
                    turns.append(turn)
                    turn_id += 1
                    pending_obs = ""
                    pending_input = ""

        return turns

    def _extract_entry_action(self, entry: Dict[str, Any]) -> str:
        """Extract command/tool action from explicit fields or provider metadata."""
        explicit_action = self._normalize_content(entry.get('action', ''))
        if explicit_action.strip():
            return explicit_action.strip()

        extra = entry.get('extra')
        if isinstance(extra, dict):
            actions = extra.get('actions')
            if isinstance(actions, list):
                commands = []
                for action in actions:
                    if not isinstance(action, dict):
                        continue
                    command = self._normalize_content(action.get('command', ''))
                    if command.strip():
                        commands.append(command.strip())
                if commands:
                    return "\n".join(commands)

        tool_calls = entry.get('tool_calls')
        if isinstance(tool_calls, list):
            commands = []
            for tool_call in tool_calls:
                if not isinstance(tool_call, dict):
                    continue
                function = tool_call.get('function')
                if not isinstance(function, dict):
                    continue
                name = self._normalize_content(function.get('name', '')).strip()
                arguments = self._normalize_content(function.get('arguments', '')).strip()
                if name and arguments:
                    commands.append(f"{name} {arguments}".strip())
                elif name:
                    commands.append(name)
            if commands:
                return "\n".join(commands)

        return ""

    def _extract_entry_thought(self, entry: Dict[str, Any]) -> str:
        """Extract reasoning from explicit fields or provider metadata."""
        explicit_thought = self._normalize_content(entry.get('thought', ''))
        if explicit_thought:
            return explicit_thought

        extra = entry.get('extra')
        if not isinstance(extra, dict):
            return ""

        response = extra.get('response')
        if not isinstance(response, dict):
            return ""

        choices = response.get('choices')
        if not isinstance(choices, list):
            return ""

        for choice in choices:
            if not isinstance(choice, dict):
                continue
            message = choice.get('message')
            if not isinstance(message, dict):
                continue

            reasoning = message.get('reasoning')
            if isinstance(reasoning, str) and reasoning.strip():
                return reasoning.strip()

            reasoning_details = message.get('reasoning_details')
            if isinstance(reasoning_details, list):
                parts = []
                for detail in reasoning_details:
                    if not isinstance(detail, dict):
                        continue
                    text = detail.get('text')
                    if isinstance(text, str) and text.strip():
                        parts.append(text.strip())
                if parts:
                    return "\n".join(parts)

        content = self._normalize_content(entry.get('content', ''))
        if content:
            extracted_thought, _ = self._extract_thought_action(content)
            if extracted_thought:
                return extracted_thought

        return ""

    def _parse_info_log(self, log_file: Path) -> List[Turn]:
        """Parse .info.log file with precise structural delimiter blocks."""
        turns = []
        turn_id = 0

        try:
            with open(log_file, 'r', encoding='utf-8') as f:
                content = f.read()
        except (IOError, UnicodeDecodeError):
            return turns

        prompt, _ = self._extract_info_log_prompts(log_file)
        pending_input = prompt

        # Split on the model input marker to associate each step with its prompt.
        input_blocks = re.split(r'🤖 MODEL INPUT', content)

        if len(input_blocks) > 1:
            for block in input_blocks[1:]:
                thought_idx = block.find('💭 THOUGHT')
                action_idx = block.find('🎬 ACTION')
                obs_idx = block.find('OBSERVATION:')
                step_match = re.search(r'=+\s*STEP\s+\d+\s*=+', block)

                # Find the boundary where the Input text ends
                first_marker = len(block)
                if step_match and step_match.start() < first_marker:
                    first_marker = step_match.start()
                if thought_idx != -1 and thought_idx < first_marker:
                    first_marker = thought_idx
                if action_idx != -1 and action_idx < first_marker:
                    first_marker = action_idx

                raw_input = block[:first_marker]

                raw_thought = ""
                if thought_idx != -1:
                    end_thought = len(block)
                    if action_idx != -1: end_thought = min(end_thought, action_idx)
                    elif obs_idx != -1: end_thought = min(end_thought, obs_idx)
                    raw_thought = block[thought_idx + len('💭 THOUGHT'):end_thought]

                raw_action = ""
                if action_idx != -1:
                    end_action = len(block)
                    if obs_idx != -1: end_action = min(end_action, obs_idx)
                    raw_action = block[action_idx + len('🎬 ACTION'):end_action]

                raw_obs = ""
                if obs_idx != -1:
                    raw_obs = block[obs_idx + len('OBSERVATION:'):]

                def clean_log(text):
                    """Remove timestamp noise and step headers."""
                    lines = []
                    for line in text.split('\n'):
                        if not re.match(r'^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}', line) and not re.match(r'^=+\s*STEP', line):
                            lines.append(line)
                    return '\n'.join(lines).strip()

                model_input = clean_log(raw_input)
                thought = clean_log(raw_thought)
                action_text = clean_log(raw_action)
                observation = clean_log(raw_obs)

                if action_text or thought:
                    response = '\n'.join(x for x in [thought, action_text] if x).strip()
                    turn = Turn(
                        turn_id=turn_id,
                        # If a real model input block was captured, use it. Otherwise fallback.
                        input=model_input if model_input else pending_input,
                        response=response,
                        thought=thought,
                        action=action_text,
                        observation=observation,
                    )
                    turn.action_type = self.classifier.classify(action_text)
                    turns.append(turn)
                    turn_id += 1

                    if observation:
                        pending_input = observation

            if turns:
                return turns

        # Fallback: look for explicit command patterns if no MODEL INPUT blocks existed
        action_patterns = [
            r'Running command:\s*(.+?)(?:\n|$)',
            r'Executing:\s*(.+?)(?:\n|$)',
        ]

        for pattern in action_patterns:
            matches = re.findall(pattern, content, re.MULTILINE)
            for match in matches:
                action = match.strip()
                if action and len(action) > 2:
                    turn = Turn(
                        turn_id=turn_id,
                        input=pending_input,
                        response=action,
                        thought='',
                        action=action,
                        observation='',
                    )
                    turn.action_type = self.classifier.classify(action)
                    turns.append(turn)
                    turn_id += 1

        return turns

    def _extract_info_log_prompts(self, log_file: Path) -> Tuple[str, str]:
        """Extract task prompt and system prompt from .info.log preamble."""
        try:
            with open(log_file, 'r', encoding='utf-8') as f:
                content = f.read()
        except (IOError, UnicodeDecodeError):
            return "", ""

        system_prompt = ""
        prompt = ""

        system_match = re.search(
            r'SYSTEM \(main\)\n(.*?)(?=\n\d{4}-\d{2}-\d{2}.*?🤖 MODEL INPUT|\n\d{4}-\d{2}-\d{2}.*?=+\s*STEP|\Z)',
            content,
            re.DOTALL,
        )
        if system_match:
            system_prompt = system_match.group(1).strip()

        prompt_match = re.search(
            r'🤖 MODEL INPUT\n(.*?)(?=\n\d{4}-\d{2}-\d{2}.*?=+\s*STEP\s+1|\Z)',
            content,
            re.DOTALL,
        )
        if prompt_match:
            prompt = prompt_match.group(1).strip()

        return prompt, system_prompt

    def parse_file(self, file_path: Path) -> Tuple[List[Turn], Dict[str, Any]]:
        """Parse file - delegates to parse_directory for parent."""
        if file_path.is_dir():
            return self.parse_directory(file_path)
        return [], {'format_type': self.format_type, 'prompt': '', 'system_prompt': ''}

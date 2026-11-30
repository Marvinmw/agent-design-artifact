"""
Parser for AutoCodeRover format trajectories.

Handles: 20241108_autocoderover-v2.0-*, 20250122_autocoderover-v2.1-*

Structure: trajs/<instance_id>/
  - attempt_0/
    - context_retrieval_agent.json  (chat format, JSON array)
    - patching_agent.json           (chat format, JSON array)
    - reproducer_agent.jsonl        (chat format, JSON Lines)
    - patch_0.diff
    - regression_test_result_0.json
    - review-patch_*.json
  - selected_patch.json
"""

import json
import re
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional

from .base import BaseParser, Turn, ActionType


class AutoCodeRoverParser(BaseParser):
    """Parser for AutoCodeRover trajectory format."""

    format_type = "autocoderover"

    COMPATIBLE_MODELS = ['autocoderover']

    def can_parse(self, file_path: Path, data: Any = None) -> bool:
        """Check if this is an AutoCodeRover directory."""
        # AutoCodeRover uses directory structure, not single files
        if file_path.is_file():
            return False

        # Check for attempt_0 subdirectory
        attempt_dir = file_path / 'attempt_0'
        if attempt_dir.exists():
            return any(
                (attempt_dir / name).exists()
                for name in (
                    'context_retrieval_agent.json',
                    'patching_agent.json',
                    'patching_agent.jsonl',
                    'reproducer_agent.json',
                    'reproducer_agent.jsonl',
                )
            )

        return False

    def parse_directory(self, dir_path: Path) -> Tuple[List[Turn], Dict[str, Any]]:
        """Parse AutoCodeRover directory structure."""
        turns = []
        turn_id = 0
        patch = ""

        attempt_dir = dir_path / 'attempt_0'
        if not attempt_dir.exists():
            return [], {'format_type': self.format_type}

        # Parse each agent's conversation in order
        # reproducer_agent uses .jsonl extension (JSON Lines)
        agent_files = [
            ('context_retrieval', 'context_retrieval_agent.json'),
            ('reproducer', 'reproducer_agent.jsonl'),
            ('patching', 'patching_agent.json'),
        ]

        for agent_name, filename in agent_files:
            agent_file = attempt_dir / filename
            if not agent_file.exists():
                # Try alternate extension
                alt = filename.replace('.jsonl', '.json') if filename.endswith('.jsonl') else filename.replace('.json', '.jsonl')
                agent_file = attempt_dir / alt
            if agent_file.exists():
                agent_turns = self._parse_chat_file(agent_file, turn_id, agent_name)
                turns.extend(agent_turns)
                turn_id += len(agent_turns)

        # Get patch from diff file or selected_patch.json
        patch_file = attempt_dir / 'patch_0.diff'
        if patch_file.exists():
            patch = patch_file.read_text()
        else:
            selected_patch = dir_path / 'selected_patch.json'
            if selected_patch.exists():
                try:
                    with open(selected_patch, encoding='utf-8', errors='replace') as f:
                        patch_data = json.load(f)
                    patch = patch_data.get('patch', patch_data.get('diff', ''))
                except (json.JSONDecodeError, IOError, KeyError):
                    pass

        # Extract prompt and system_prompt from first agent file
        prompt = ""
        system_prompt = ""
        for agent_name, filename in agent_files:
            agent_file = attempt_dir / filename
            if not agent_file.exists():
                alt = filename.replace('.jsonl', '.json') if filename.endswith('.jsonl') else filename.replace('.json', '.jsonl')
                agent_file = attempt_dir / alt
            if agent_file.exists():
                messages = self._load_messages(agent_file)
                for msg in messages:
                    role = msg.get('role', '')
                    content = msg.get('content', '')
                    if isinstance(content, list):
                        content = ' '.join(
                            c.get('text', str(c)) if isinstance(c, dict) else str(c)
                            for c in content
                        )
                    if role == 'system' and not system_prompt:
                        system_prompt = content
                    elif role == 'user' and not prompt:
                        prompt = content
                        break
                if prompt or system_prompt:
                    break

        return turns, {
            'format_type': self.format_type,
            'exit_status': 'submitted' if patch else '',
            'patch': patch,
            'prompt': prompt,
            'system_prompt': system_prompt,
        }

    def _load_messages(self, file_path: Path) -> List[Dict]:
        """Load messages from JSON array or JSON Lines file."""
        text = file_path.read_text()
        # Try JSON array first
        try:
            data = json.loads(text)
            if isinstance(data, list):
                return data
        except json.JSONDecodeError:
            pass
        # Try JSON Lines
        messages = []
        for line in text.splitlines():
            line = line.strip()
            if line:
                try:
                    messages.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return messages

    def _extract_tool_call_action(self, tool_calls: List[Dict]) -> str:
        """Extract a readable action string from tool_calls."""
        parts = []
        for tc in tool_calls:
            func = tc.get('function', {})
            name = func.get('name', '')
            args_str = func.get('arguments', '{}')
            try:
                args = json.loads(args_str)
            except (json.JSONDecodeError, TypeError):
                args = {}

            if name == 'terminal':
                # Terminal command — use the command directly
                parts.append(args.get('command', name))
            elif name == 'search':
                # Code search API call — format as search action
                action = args.get('action', 'search')
                search_args = {k: v for k, v in args.items() if k != 'action'}
                arg_str = ', '.join(f'{k}="{v}"' for k, v in search_args.items())
                parts.append(f'{action}({arg_str})')
            elif name == 'file':
                # File write/read
                action = args.get('action', 'file')
                path = args.get('path', '')
                if action == 'write':
                    parts.append(f'write_file({path})')
                else:
                    parts.append(f'{action}({path})')
            else:
                # Generic tool call
                arg_summary = ', '.join(f'{k}="{str(v)[:80]}"' for k, v in args.items())
                parts.append(f'{name}({arg_summary})')

        return ' && '.join(parts) if parts else ''

    # AutoCodeRover-specific action patterns for classification
    _EXPLORATION_PATTERNS = re.compile(
        r'^(search_class|search_method|search_code|search_class_in_file|'
        r'search_method_in_class|search_method_in_file|get_file_content|'
        r'list\b|list_tree|read)\b', re.IGNORECASE
    )
    _MODIFICATION_PATTERNS = re.compile(
        r'^(write_file|file\(|json\s*\{)', re.IGNORECASE
    )

    def _classify_action(self, action: str) -> ActionType:
        """Classify action with AutoCodeRover-specific patterns first."""
        if self._EXPLORATION_PATTERNS.search(action):
            return ActionType.EXPLORATION
        if self._MODIFICATION_PATTERNS.search(action):
            return ActionType.MODIFICATION
        # Fall back to the general bash classifier
        return self.classifier.classify(action)

    def _parse_chat_file(self, file_path: Path, start_id: int, agent_name: str) -> List[Turn]:
        """Parse a single chat JSON or JSONL file."""
        turns = []
        messages = self._load_messages(file_path)
        if not messages:
            return []

        turn_id = start_id
        current_thought = ""
        current_action = ""
        current_response = ""
        current_input = ""

        for msg in messages:
            role = msg.get('role', '')
            content = msg.get('content', '')
            tool_calls = msg.get('tool_calls')

            if isinstance(content, list):
                content = ' '.join(
                    c.get('text', str(c)) if isinstance(c, dict) else str(c)
                    for c in content
                )

            if role == 'assistant':
                current_response = json.dumps(msg, ensure_ascii=False)
                # Thought is always the assistant's content text
                if content:
                    current_thought = content
                elif not current_thought:
                    current_thought = ""

                # Action comes from tool_calls if present
                if tool_calls:
                    action = self._extract_tool_call_action(tool_calls)
                    if action:
                        current_action = action
                elif not tool_calls:
                    # No tool calls — check if content itself contains a patch
                    # (patching agent's final message with <file>/<original>/<patched>)
                    if '<file>' in content and '<patched>' in content:
                        current_action = content
                    elif not current_action:
                        # Check for search/retrieval keywords as fallback
                        thought, action = self._extract_thought_action(content)
                        if action:
                            current_action = action
                        elif 'search' in content.lower() or 'retrieve' in content.lower():
                            current_action = f"{agent_name}_search"
                        if thought:
                            current_thought = thought

            elif role == 'tool':
                # Tool response is the observation for the current action
                if current_action:
                    turn = Turn(
                        turn_id=turn_id,
                        input=current_input,
                        response=current_response,
                        thought=current_thought,
                        action=current_action,
                        observation=content[:2000] if content else '',
                        agent_phase=agent_name,
                    )
                    turn.action_type = self._classify_action(current_action)
                    turns.append(turn)
                    turn_id += 1
                    current_thought = ""
                    current_action = ""
                    current_response = ""

            elif role == 'user':
                # User messages can be observations (analysis prompts, feedback)
                # but skip system-like prompts that set up the task
                if current_action and content:
                    turn = Turn(
                        turn_id=turn_id,
                        input=current_input,
                        response=current_response,
                        thought=current_thought,
                        action=current_action,
                        observation=content[:2000],
                        agent_phase=agent_name,
                    )
                    turn.action_type = self._classify_action(current_action)
                    turns.append(turn)
                    turn_id += 1
                    current_thought = ""
                    current_action = ""
                    current_response = ""
                if content:
                    current_input = content

        # Flush pending final turn
        if current_action:
            turn = Turn(
                turn_id=turn_id,
                input=current_input,
                response=current_response,
                thought=current_thought,
                action=current_action,
                observation='',
                agent_phase=agent_name,
            )
            turn.action_type = self._classify_action(current_action)
            turns.append(turn)

        return turns

    def parse_file(self, file_path: Path) -> Tuple[List[Turn], Dict[str, Any]]:
        """Parse - delegates to parse_directory for AutoCodeRover."""
        if file_path.is_dir():
            return self.parse_directory(file_path)
        return [], {'format_type': self.format_type}

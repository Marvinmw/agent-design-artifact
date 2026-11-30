"""
Parser for Composio SWEKit agent format trajectories.

Handles: 20241016_composio_swekit, 20241025_composio_swekit

Format: .json files with langchain message serialization format.
[[{lc, type, id, kwargs}, ...]] - nested list of langchain message objects.
May be double-nested (list[list[dict]]) or triple-nested (list[list[list[dict]]]).

Tool calls may be in kwargs['tool_calls'] or kwargs['additional_kwargs']['tool_calls'].
"""

import json
import re
from pathlib import Path
from typing import List, Dict, Any, Tuple

from .base import BaseParser, Turn, ActionType


class ComposioParser(BaseParser):
    """Parser for Composio SWEKit trajectory format."""

    format_type = "composio"

    COMPATIBLE_MODELS = ['composio_swekit']

    def can_parse(self, file_path: Path, data: Any = None) -> bool:
        """Check if file is Composio/langchain format."""
        # Check for _traj.json suffix
        if not (file_path.suffix == '.json' and '_traj' in file_path.name):
            return False

        if data is None:
            try:
                with open(file_path, encoding='utf-8', errors='replace') as f:
                    data = json.load(f)
            except (json.JSONDecodeError, IOError):
                return False

        # Composio uses nested list structure with langchain messages
        if not isinstance(data, list):
            return False

        if len(data) == 0:
            return False

        # Drill down through nesting to find a dict
        first_msg = data[0]
        while isinstance(first_msg, list) and len(first_msg) > 0:
            first_msg = first_msg[0]

        if not isinstance(first_msg, dict):
            return False

        # Check for langchain structure
        return (
            'lc' in first_msg and
            'id' in first_msg and
            isinstance(first_msg['id'], list) and
            len(first_msg['id']) > 0 and
            'langchain' in first_msg['id'][0]
        )

    def _flatten_messages(self, data: Any) -> List[Dict]:
        """Recursively flatten nested lists to extract all message dicts."""
        messages = []
        if isinstance(data, list):
            for item in data:
                messages.extend(self._flatten_messages(item))
        elif isinstance(data, dict):
            messages.append(data)
        return messages

    def _extract_tool_calls(self, kwargs: Dict) -> List[Dict]:
        """Extract tool_calls from kwargs, checking both locations."""
        # Check direct kwargs.tool_calls first (20241016 format)
        tool_calls = kwargs.get('tool_calls', [])
        if tool_calls and isinstance(tool_calls, list):
            return tool_calls
        # Fall back to kwargs.additional_kwargs.tool_calls (20241025 format)
        additional_kwargs = kwargs.get('additional_kwargs', {})
        tool_calls = additional_kwargs.get('tool_calls', [])
        if tool_calls and isinstance(tool_calls, list):
            return tool_calls
        return []

    # Composio-specific action classification patterns
    _EXPLORATION_PATTERNS = re.compile(
        r'(CODE_ANALYSIS_TOOL_GET|CODE_ANALYSIS_TOOL_SEARCH|'
        r'FILETOOL_OPEN_FILE|FILETOOL_LIST|'
        r'FILETOOL_FIND_FILE|FILETOOL_SEARCH_WORD|FILETOOL_GIT_REPO_TREE|'
        r'GET_METHOD_BODY|GET_CLASS_INFO|GET_METHOD_SIGNATURE)', re.IGNORECASE
    )
    _MODIFICATION_PATTERNS = re.compile(
        r'(FILETOOL_EDIT_FILE|FILETOOL_WRITE|FILETOOL_CREATE_FILE|'
        r'FILETOOL_GIT_PATCH|PATCH_COMPLETED|EDIT\s*FILE)', re.IGNORECASE
    )
    _NAVIGATION_PATTERNS = re.compile(
        r'(FILETOOL_SCROLL|FILETOOL_CHANGE_DIR|FILETOOL_CHANGE_WORKING_DIR|'
        r'ANALYZE\s*CODE)', re.IGNORECASE
    )
    _TEST_PATTERNS = re.compile(
        r'(CODE_ANALYSIS_TOOL_RUN_TESTS|RUN_TESTS|'
        r'CMDMANAGERTOOL_EXEC_COMMAND.*(?:pytest|test|python\s+-m)|'
        r'CMDMANAGERTOOL.*test)', re.IGNORECASE
    )
    _UTILITY_PATTERNS = re.compile(
        r'(CMDMANAGERTOOL_EXEC_COMMAND|SHELLTOOL|SHELL_COMMAND|'
        r'FILETOOL_EXECUTE_SHELL|GIT_DIFF|HISTORYFETCHERTOOL)', re.IGNORECASE
    )

    def _classify_action(self, action: str) -> ActionType:
        """Classify action with Composio-specific patterns first."""
        if self._EXPLORATION_PATTERNS.search(action):
            return ActionType.EXPLORATION
        if self._MODIFICATION_PATTERNS.search(action):
            return ActionType.MODIFICATION
        if self._TEST_PATTERNS.search(action):
            return ActionType.TEST
        if self._NAVIGATION_PATTERNS.search(action):
            return ActionType.NAVIGATION
        if self._UTILITY_PATTERNS.search(action):
            return ActionType.UTILITY
        # Fall back to the general bash classifier
        return self.classifier.classify(action)

    def _format_tool_call(self, tc: Dict) -> str:
        """Format a single tool call into a readable action string."""
        if not isinstance(tc, dict):
            return ''
        # Handle both OpenAI format (function.name/arguments) and direct format (name/args)
        func = tc.get('function', {})
        tc_name = func.get('name', '') or tc.get('name', '')
        tc_args = func.get('arguments', '') or tc.get('args', '')
        if not tc_name:
            return ''
        if isinstance(tc_args, dict):
            tc_args = json.dumps(tc_args)
        return f"{tc_name}({tc_args})" if tc_args else tc_name

    def parse_file(self, file_path: Path) -> Tuple[List[Turn], Dict[str, Any]]:
        """Parse Composio format trajectory file."""
        with open(file_path, encoding='utf-8', errors='replace') as f:
            data = json.load(f)

        turns = []
        turn_id = 0
        prompt = ""
        system_prompt = ""

        # Recursively flatten all nesting levels
        messages = self._flatten_messages(data)

        current_thought = ""
        current_action = ""
        current_response = ""
        pending_input = ""

        # Action keywords used by Composio agent
        action_keywords = ["ANALYZE CODE", "EDIT FILE", "PATCH COMPLETED",
                          "FILETOOL_OPEN_FILE", "FILETOOL_GIT_REPO_TREE",
                          "FILETOOL_GIT_PATCH"]

        for msg in messages:
            if not isinstance(msg, dict):
                continue

            msg_id = msg.get('id', [])
            msg_type = msg_id[-1] if msg_id else ''
            kwargs = msg.get('kwargs', {})
            content = kwargs.get('content', '')

            if msg_type == 'SystemMessage':
                if not system_prompt:
                    system_prompt = content
                continue

            if msg_type == 'HumanMessage' and not prompt and content and content != 'Placeholder message':
                prompt = content
                pending_input = content

            if msg_type == 'AIMessage':
                # Agent message - extract thought and action(s)
                thought = content
                action = ""
                current_response = json.dumps(msg)

                # Extract tool calls from both possible locations
                tool_calls = self._extract_tool_calls(kwargs)
                if tool_calls:
                    # Format ALL tool calls (not just the first one)
                    actions = [self._format_tool_call(tc) for tc in tool_calls]
                    actions = [a for a in actions if a]  # Filter empty
                    if actions:
                        action = ' && '.join(actions)
                    if not thought:
                        thought_parts = []
                        for tc in tool_calls:
                            args = tc.get('args', {})
                            if isinstance(args, dict):
                                tc_thought = args.get('thought', '')
                                if tc_thought:
                                    thought_parts.append(str(tc_thought))
                        if thought_parts:
                            thought = '\n'.join(thought_parts)

                # Look for action keywords if no tool call found
                if not action:
                    for keyword in action_keywords:
                        if keyword in content:
                            parts = content.split(keyword, 1)
                            thought = parts[0].strip()
                            action = keyword
                            break

                if not action:
                    # Try to extract from code blocks
                    ext_thought, ext_action = self._extract_thought_action(content)
                    if ext_action:
                        thought = ext_thought if ext_thought else thought
                        action = ext_action

                current_thought = thought if thought else current_thought
                if action:
                    current_action = action

            elif msg_type in ('HumanMessage', 'FunctionMessage'):
                # Human/tool response - this is an observation
                if not content or content == 'Placeholder message':
                    continue

                if current_thought or current_action:
                    turn = Turn(
                        turn_id=turn_id,
                        input=pending_input,
                        response=current_response,
                        thought=current_thought,
                        action=current_action if current_action else 'analyze',
                        observation=content,
                    )
                    turn.action_type = self._classify_action(turn.action)
                    turns.append(turn)
                    turn_id += 1
                    pending_input = content
                    current_thought = ""
                    current_action = ""

            elif msg_type == 'ToolMessage':
                # Direct tool response
                if current_action:
                    turn = Turn(
                        turn_id=turn_id,
                        input=pending_input,
                        response=current_response,
                        thought=current_thought,
                        action=current_action,
                        observation=content if content else '',
                    )
                    turn.action_type = self._classify_action(current_action)
                    turns.append(turn)
                    turn_id += 1
                    pending_input = content if content else pending_input
                    current_thought = ""
                    current_action = ""

        # Flush pending final turn
        if current_action:
            turn = Turn(
                turn_id=turn_id,
                input=pending_input,
                response=current_response,
                thought=current_thought,
                action=current_action,
                observation='',
            )
            turn.action_type = self._classify_action(current_action)
            turns.append(turn)

        return turns, {
            'format_type': self.format_type,
            'exit_status': '',
            'patch': '',
            'prompt': prompt,
            'system_prompt': system_prompt,
        }

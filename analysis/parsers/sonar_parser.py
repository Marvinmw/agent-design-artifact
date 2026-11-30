"""
Parser for Sonar Foundation agent format trajectories.

Handles: 20251103_sonar-foundation-agent_claude-sonnet-4-5

Format: JSON files with list of messages containing role/blocks structure.
The actual agent actions are implicit in 'thinking' blocks -- text blocks and
tool responses are empty. Each assistant(thinking)->tool cycle = one action.
"""

import json
import re
from pathlib import Path
from typing import List, Dict, Any, Tuple

from .base import BaseParser, Turn, ActionType


class SonarParser(BaseParser):
    """Parser for Sonar Foundation agent trajectory format."""

    format_type = "sonar"

    COMPATIBLE_MODELS = ['sonar-foundation-agent']

    def can_parse(self, file_path: Path, data: Any = None) -> bool:
        """Check if file is Sonar format."""
        if file_path.suffix != '.json':
            return False

        if data is None:
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
            except (json.JSONDecodeError, IOError):
                return False

        # Check for list of messages with role/blocks structure
        if isinstance(data, list) and data:
            first = data[0]
            if isinstance(first, dict):
                return 'role' in first and 'blocks' in first
        return False

    def parse_file(self, file_path: Path) -> Tuple[List[Turn], Dict[str, Any]]:
        """Parse Sonar format trajectory file.

        Sonar trajectories have thinking blocks with implicit actions and
        empty text/tool blocks. Each assistant->tool cycle is one turn.
        """
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        turns = []
        turn_id = 0
        current_thought = ""
        current_response = ""  # Full raw assistant message content
        last_observation = ""  # Tracks previous observation (input for next turn)

        # Extract system_prompt and prompt from the conversation
        system_prompt = ""
        prompt = ""
        for msg in data:
            if not isinstance(msg, dict):
                continue
            role = msg.get('role', '')
            if role == 'system' and not system_prompt:
                blocks = msg.get('blocks', msg.get('content', []))
                if isinstance(blocks, str):
                    system_prompt = blocks
                elif isinstance(blocks, list):
                    for block in blocks:
                        if isinstance(block, dict):
                            raw = block.get('content', block.get('text', ''))
                            if isinstance(raw, str) and raw.strip():
                                system_prompt = raw
                                break
            elif role == 'user' and not prompt:
                blocks = msg.get('blocks', msg.get('content', []))
                if isinstance(blocks, str):
                    prompt = blocks
                elif isinstance(blocks, list):
                    for block in blocks:
                        if isinstance(block, dict):
                            raw = block.get('content', block.get('text', ''))
                            if isinstance(raw, str) and raw.strip():
                                prompt = raw
                                break
            if system_prompt and prompt:
                break
        last_observation = prompt

        for msg in data:
            if not isinstance(msg, dict):
                continue

            role = msg.get('role', '')
            blocks = msg.get('blocks', msg.get('content', []))

            if isinstance(blocks, str):
                blocks = [{'block_type': 'text', 'content': blocks}]
            elif not isinstance(blocks, list):
                blocks = []

            if role == 'assistant':
                # Build full response from all blocks
                response_parts = []
                for block in blocks:
                    if isinstance(block, dict):
                        raw = block.get('content', block.get('text', ''))
                        if isinstance(raw, str) and raw.strip():
                            response_parts.append(raw)
                        elif isinstance(raw, dict):
                            response_parts.append(raw.get('text', str(raw)))
                current_response = '\n'.join(response_parts)

                # Extract thinking content
                for block in blocks:
                    if not isinstance(block, dict):
                        continue
                    block_type = block.get('block_type', block.get('type', ''))
                    raw_content = block.get('content', block.get('text', ''))
                    if isinstance(raw_content, dict):
                        content = raw_content.get('text', str(raw_content))
                    else:
                        content = raw_content if isinstance(raw_content, str) else str(raw_content)

                    if block_type == 'thinking' and content.strip():
                        current_thought = content

                    elif block_type == 'tool_use':
                        # If there are explicit tool_use blocks, handle them
                        tool_name = block.get('name', '')
                        tool_input = block.get('input', {})
                        if tool_name:
                            action = self._format_tool_action(tool_name, tool_input)
                            turn = Turn(
                                turn_id=turn_id,
                                input=last_observation,
                                response=current_response,
                                thought=current_thought,
                                action=action,
                                observation='',
                            )
                            turn.action_type = self.classifier.classify(action)
                            turns.append(turn)
                            turn_id += 1
                            current_thought = ""
                            current_response = ""

            elif role == 'tool' and current_thought:
                # Each tool response completes one action cycle.
                # Classify the action from the thinking block content.
                action, action_type = self._classify_thinking_action(current_thought)

                # Extract observation from tool blocks
                obs_parts = []
                for block in blocks:
                    if isinstance(block, dict):
                        raw = block.get('content', block.get('text', ''))
                        if isinstance(raw, str) and raw.strip():
                            obs_parts.append(raw)
                        elif isinstance(raw, dict):
                            obs_parts.append(raw.get('text', str(raw)))
                observation = '\n'.join(obs_parts)

                turn = Turn(
                    turn_id=turn_id,
                    input=last_observation,
                    response=current_response,
                    thought=current_thought,
                    action=action,
                    observation=observation,
                )
                turn.action_type = action_type
                turns.append(turn)
                turn_id += 1
                last_observation = observation if observation else last_observation
                current_thought = ""
                current_response = ""

            elif role == 'user':
                # Track user message content as potential input
                user_parts = []
                for block in blocks:
                    if isinstance(block, dict):
                        raw = block.get('content', block.get('text', ''))
                        if isinstance(raw, str) and raw.strip():
                            user_parts.append(raw)
                if user_parts:
                    last_observation = '\n'.join(user_parts)

        # Flush final pending thought
        if current_thought:
            action, action_type = self._classify_thinking_action(current_thought)
            turn = Turn(
                turn_id=turn_id,
                input=last_observation,
                response=current_response,
                thought=current_thought,
                action=action,
                observation='',
            )
            turn.action_type = action_type
            turns.append(turn)

        return turns, {
            'format_type': self.format_type,
            'exit_status': '',
            'patch': '',
            'prompt': prompt,
            'system_prompt': system_prompt,
        }

    def _classify_thinking_action(self, thinking: str) -> Tuple[str, ActionType]:
        """Classify the implicit action from a thinking block's text."""
        text = thinking.lower()

        # Test-related actions
        if re.search(r'\b(run|running|execute|executing)\b.{0,30}\b(test|pytest|unittest|nose)', text):
            return 'run tests', ActionType.TEST
        if re.search(r'\b(reproduce|reproducing)\b.{0,20}\b(issue|bug|error|problem)', text):
            return 'reproduce issue', ActionType.TEST
        if re.search(r'\b(test|verify|check|confirm)\b.{0,30}\b(fix|change|patch|solution|work)', text):
            return 'verify fix', ActionType.TEST
        if re.search(r'\blet me (test|try|run)\b', text):
            if 'test' in text[text.find('let me'):text.find('let me')+40]:
                return 'run tests', ActionType.TEST

        # Modification actions
        if re.search(r'\b(fix|implement|apply|make|making)\b.{0,20}\b(fix|change|patch|modification)', text):
            return 'apply fix', ActionType.MODIFICATION
        if re.search(r'\b(edit|modify|update|change|replace|revert|restore)\b.{0,20}\b(file|code|line|function)', text):
            return 'edit file', ActionType.MODIFICATION
        if re.search(r'\b(implement|add|create|write)\b.{0,20}\b(fix|solution|patch|code|function|method)', text):
            return 'implement fix', ActionType.MODIFICATION
        if 'the fix is' in text or "i've made the fix" in text or "i've fixed" in text:
            return 'apply fix', ActionType.MODIFICATION

        # Navigation / exploration
        if re.search(r'\b(look at|looking at|examine|read|open|view)\b.{0,30}\b(file|code|source|module|class|function|test)', text):
            return 'view file', ActionType.NAVIGATION
        if re.search(r'\b(find|search|grep|locate)\b.{0,30}\b(file|code|function|class|where|usage)', text):
            return 'search code', ActionType.EXPLORATION
        if re.search(r'\b(understand|trace|debug|analyze|check)\b.{0,30}\b(code|issue|bug|logic|behavior|flow)', text):
            return 'analyze code', ActionType.EXPLORATION
        if re.search(r'\blet me (start by|first)\b.{0,30}\b(look|understand|read|examin)', text):
            return 'explore code', ActionType.NAVIGATION

        # Fallback: use keywords
        if any(w in text for w in ('fix', 'implement', 'patch', 'apply', 'modify', 'edit', 'change')):
            return 'modify code', ActionType.MODIFICATION
        if any(w in text for w in ('look', 'read', 'view', 'open', 'check', 'see')):
            return 'view file', ActionType.NAVIGATION
        if any(w in text for w in ('find', 'search', 'grep', 'locate', 'explore')):
            return 'search code', ActionType.EXPLORATION
        if any(w in text for w in ('test', 'run', 'execute', 'verify', 'reproduce')):
            return 'run tests', ActionType.TEST

        # Default: treat as exploration (agent is reasoning about the problem)
        return 'analyze', ActionType.EXPLORATION

    def _format_tool_action(self, tool_name: str, tool_input: Any) -> str:
        """Format tool name and input into action string."""
        if not tool_input:
            return tool_name

        if isinstance(tool_input, dict):
            if 'command' in tool_input:
                return tool_input['command']
            elif 'path' in tool_input:
                return f"{tool_name} {tool_input['path']}"
            elif 'file_path' in tool_input:
                return f"{tool_name} {tool_input['file_path']}"
            elif 'query' in tool_input:
                return f"{tool_name} '{tool_input['query']}'"
            else:
                return tool_name

        return f"{tool_name} {str(tool_input)}"

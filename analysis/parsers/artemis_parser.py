"""
Parser for Artemis agent format trajectories.

Handles: 20250924_artemis_agent_v2

Format: .log/.txt files with structured JSON messages containing role/content/toolCalls.
"""

import json
import ast
import re
from pathlib import Path
from typing import List, Dict, Any, Tuple

from .base import BaseParser, Turn, ActionType


class ArtemisParser(BaseParser):
    """Parser for Artemis agent trajectory format."""

    format_type = "artemis"

    COMPATIBLE_MODELS = ['artemis_agent']

    def can_parse(self, file_path: Path, data: Any = None) -> bool:
        """Check if file is Artemis format."""
        if file_path.suffix not in ('.log', '.txt'):
            return False

        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read(5000)

            # Artemis has specific log format with artemis_agent and serialized message payloads
            has_artemis = 'artemis_agent' in content
            has_message_payload = (
                'New message' in content or
                'ainvoke:104 - [' in content or
                'ainvoke:88 - [' in content
            )
            has_json_role = (
                '"role":' in content or
                '"type": "ai"' in content or
                'AIMessage(content=' in content or
                'HumanMessage(content=' in content or
                'tool_calls=[' in content
            )

            return has_artemis and has_message_payload and has_json_role
        except Exception:
            return False

    def parse_file(self, file_path: Path) -> Tuple[List[Turn], Dict[str, Any]]:
        """Parse Artemis format trajectory file."""
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()

        turns = []
        turn_id = 0

        messages = []
        # Old format: New message (uuid): \n{ ... }
        message_pattern = r'New message \([^)]+\):\s*\n(\{[\s\S]*?\n\})'
        for match in re.finditer(message_pattern, content):
            try:
                messages.append(json.loads(match.group(1)))
            except json.JSONDecodeError:
                continue

        # Newer format: ...ainvoke:104 - [[ "messages", [ { ... } ] ]]
        if not messages:
            for block in re.finditer(r'(?ms)ainvoke:104 - (\[\s*\[\s*"messages".*?)(?=^\d{4}-\d{2}-\d{2} |\Z)', content):
                try:
                    payload = json.loads(block.group(1))
                except json.JSONDecodeError:
                    continue
                if isinstance(payload, list):
                    for item in payload:
                        if isinstance(item, list) and len(item) == 2 and item[0] == "messages":
                            msg_list = item[1]
                            if isinstance(msg_list, list):
                                for msg in msg_list:
                                    if isinstance(msg, dict):
                                        # Normalize langchain-style "type" payloads to role names.
                                        if 'role' not in msg and 'type' in msg:
                                            msg['role'] = 'assistant' if msg.get('type') == 'ai' else msg.get('type', '')
                                        messages.append(msg)

        # Extract prompt and system_prompt from first system/user messages
        prompt_text = ''
        system_prompt = ''
        for msg in messages:
            role = msg.get('role', '')
            msg_content = msg.get('content', '')
            if role == 'system' and not system_prompt and isinstance(msg_content, str):
                system_prompt = msg_content
            elif role == 'user' and not prompt_text and isinstance(msg_content, str):
                prompt_text = msg_content

        if not system_prompt:
            system_prompt = self._extract_legacy_message_content(content, 'SystemMessage')
        if not prompt_text:
            prompt_text = self._extract_legacy_message_content(content, 'HumanMessage')

        current_thought = ""
        current_input = prompt_text
        last_observation = ""

        for msg in messages:
            role = msg.get('role', '')
            msg_content = msg.get('content', '')
            tool_calls = msg.get('toolCalls', msg.get('tool_calls', []))
            thinking_blocks = msg.get('thinkingBlocks', msg.get('thinking_blocks', []))

            # Extract thought from thinking blocks
            if thinking_blocks:
                for block in thinking_blocks:
                    if block.get('type') == 'thinking':
                        current_thought = block.get('thinking', '')
                        break

            if role == 'assistant':
                # Build raw response from the full message
                raw_response = json.dumps(msg)

                # Process tool calls
                for tool_call in tool_calls:
                    tool_name = tool_call.get('name', '')
                    tool_args = tool_call.get('args', {})

                    if tool_name:
                        action = self._format_tool_action(tool_name, tool_args)

                        turn = Turn(
                            turn_id=turn_id,
                            input=current_input or last_observation,
                            response=raw_response,
                            thought=current_thought or msg_content,
                            action=action,
                            observation='',
                        )
                        turn.action_type = self.classifier.classify(action)
                        turns.append(turn)
                        turn_id += 1
                        current_thought = ""

            elif role == 'tool' and turns:
                # Add tool result as observation
                tool_content = msg.get('content', '')
                turns[-1].observation = tool_content if tool_content else ''
                last_observation = turns[-1].observation

            elif role == 'user':
                current_input = msg_content if isinstance(msg_content, str) else str(msg_content)
                if current_input:
                    last_observation = current_input

        return turns, {
            'format_type': self.format_type,
            'exit_status': '',
            'patch': '',
            'prompt': prompt_text,
            'system_prompt': system_prompt,
        }

    def _format_tool_action(self, tool_name: str, args: Dict) -> str:
        """Format tool name and args into action string."""
        if not args:
            return tool_name

        # Common arg patterns
        if 'root' in args:
            return f"{tool_name} {args['root']}"
        elif 'path' in args:
            return f"{tool_name} {args['path']}"
        elif 'file_path' in args:
            return f"{tool_name} {args['file_path']}"
        elif 'command' in args:
            return args['command']
        elif 'query' in args:
            return f"{tool_name} '{args['query'][:50]}'"
        else:
            return tool_name

    def _extract_legacy_message_content(self, content: str, msg_type: str) -> str:
        """Extract prompt text from old langchain repr-style transcript lines."""
        match = re.search(rf'{msg_type}\(content=(["\'])(.*?)(?<!\\)\1', content, re.DOTALL)
        if not match:
            return ''
        quote = match.group(1)
        body = match.group(2)
        try:
            return ast.literal_eval(f'{quote}{body}{quote}')
        except Exception:
            return body

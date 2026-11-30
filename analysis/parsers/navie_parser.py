"""
Parser for AppMap Navie agent format trajectories.

Handles: 20241106_navie-2-gpt4o-sonnet

Format: .jsonl files with {type, message: {role, content}, timestamp} per line.
Multi-phase conversation: search → context retrieval → solution planning → code generation → testing.

Navie is a non-bash agent. Its "actions" are structured outputs:
- JSON file lists → NAVIGATION
- JSON search queries (context/instructions/terms) → EXPLORATION
- Solution planning/analysis text → MODIFICATION
- Code change proposals (with diffs) → MODIFICATION
"""

import json
import re
from pathlib import Path
from typing import List, Dict, Any, Tuple

from .base import BaseParser, Turn, ActionType


class NavieParser(BaseParser):
    """Parser for AppMap Navie agent trajectory format."""

    format_type = "navie"

    COMPATIBLE_MODELS = ['navie']

    def can_parse(self, file_path: Path, data: Any = None) -> bool:
        """Check if file is Navie JSONL format."""
        if file_path.suffix != '.jsonl':
            return False

        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                first_line = f.readline()

            entry = json.loads(first_line)
            # Navie format: {type: "sent"|"received", message: {role, content}, timestamp}
            return (
                isinstance(entry, dict)
                and 'type' in entry
                and 'message' in entry
                and isinstance(entry['message'], dict)
                and 'role' in entry['message']
            )
        except (json.JSONDecodeError, IOError, KeyError):
            return False

    def parse_file(self, file_path: Path) -> Tuple[List[Turn], Dict[str, Any]]:
        """Parse Navie JSONL format trajectory file."""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                lines = f.readlines()
        except (IOError, UnicodeDecodeError):
            return [], {'format_type': self.format_type, 'prompt': '', 'system_prompt': ''}

        # Extract messages from JSONL wrapper
        messages = []
        for line in lines:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
                if isinstance(entry, dict) and 'message' in entry:
                    messages.append(entry['message'])
            except json.JSONDecodeError:
                continue

        turns = []
        turn_id = 0
        current_thought = ""
        current_action = ""
        current_action_type = None
        current_response = ""
        current_input = ""
        system_prompt = ""
        prompt = ""

        for msg in messages:
            if not isinstance(msg, dict):
                continue

            role = msg.get('role', '')
            content = msg.get('content', '')
            if not content:
                continue

            if role == 'system':
                # System messages indicate phase (Task: Search, Task: Generate, etc.)
                if not system_prompt:
                    system_prompt = content
                continue

            if role == 'assistant':
                action, action_type = self._classify_navie_action(content)
                current_thought = content
                current_response = content
                if action:
                    current_action = action
                    current_action_type = action_type

            elif role == 'user' and current_action:
                # Skip system-like prompts
                if content.startswith(('**Task:', 'Your name is', 'You are')):
                    if not prompt:
                        prompt = content
                    continue

                turn = Turn(
                    turn_id=turn_id,
                    input=current_input,
                    response=current_response,
                    thought=current_thought,
                    action=current_action,
                    observation=content,
                )
                turn.action_type = current_action_type or ActionType.UNKNOWN
                turns.append(turn)
                turn_id += 1
                current_thought = ""
                current_action = ""
                current_action_type = None
                current_response = ""
                current_input = content

            elif role == 'user':
                current_input = content
                if not prompt:
                    prompt = content

        # Flush pending final turn
        if current_action:
            turn = Turn(
                turn_id=turn_id,
                input=current_input,
                response=current_response,
                thought=current_thought,
                action=current_action,
                observation='',
            )
            turn.action_type = current_action_type or ActionType.UNKNOWN
            turns.append(turn)

        return turns, {
            'format_type': self.format_type,
            'exit_status': '',
            'patch': '',
            'prompt': prompt,
            'system_prompt': system_prompt,
        }

    def _classify_navie_action(self, content: str) -> Tuple[str, ActionType]:
        """Classify Navie assistant output into action type.

        Returns (action_text, action_type) tuple.
        """
        content_stripped = content.strip()

        # JSON search query: {"context": ..., "instructions": ..., "terms": [...]}
        try:
            parsed = json.loads(content_stripped)
            if isinstance(parsed, dict) and 'terms' in parsed:
                terms = parsed.get('terms', [])
                return f"search {' '.join(str(t) for t in terms[:5])}", ActionType.EXPLORATION
        except (json.JSONDecodeError, ValueError):
            pass

        # JSON file list: ["path/to/file.py", ...]
        try:
            # Check for code-block wrapped JSON
            json_match = re.search(r'```json\s*\n(.*?)\n```', content_stripped, re.DOTALL)
            json_str = json_match.group(1) if json_match else content_stripped
            parsed = json.loads(json_str)
            if isinstance(parsed, list) and parsed and all(isinstance(x, str) for x in parsed):
                return f"identify files: {', '.join(parsed[:3])}", ActionType.NAVIGATION
        except (json.JSONDecodeError, ValueError):
            pass

        # Code change proposal (has diff-like content or code blocks with modifications)
        if any(marker in content for marker in ['```diff', '--- a/', '+++ b/', '<<<<<<']):
            return content_stripped[:200], ActionType.MODIFICATION

        # Solution planning / code generation (longer text with code blocks)
        if '```' in content and len(content) > 200:
            return content_stripped[:200], ActionType.MODIFICATION

        # Analysis / reasoning text
        if len(content) > 100:
            return content_stripped[:200], ActionType.EXPLORATION

        # Short content - likely a brief response
        if content_stripped:
            return content_stripped[:200], ActionType.UTILITY

        return "", ActionType.UNKNOWN

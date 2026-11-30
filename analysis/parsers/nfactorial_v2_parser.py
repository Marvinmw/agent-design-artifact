"""
Parser for nfactorial v2 agent format trajectories.

Handles: 20241007_nfactorial (and similar execution-trace formats)

Format: .log files with bash command executions and output logs.
"""

import re
from pathlib import Path
from typing import List, Dict, Any, Tuple

from .base import BaseParser, Turn, ActionType


class NFactorialV2Parser(BaseParser):
    """Parser for nfactorial v2 (execution trace) format."""

    format_type = "nfactorial_v2"

    COMPATIBLE_MODELS = ['nfactorial']

    def can_parse(self, file_path: Path, data: Any = None) -> bool:
        """Check if file is nfactorial v2 format (execution traces)."""
        if file_path.suffix != '.log':
            return False

        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read(50000)

            # nfactorial v2 has bash script blocks with conda activate
            has_bash_blocks = '#!/bin/bash' in content and 'conda activate' in content
            # Timestamp can be followed by ANSI codes (e.g., \x1b[92m) or plain [
            has_timestamp_format = bool(re.search(r'\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3} - ', content))
            bash_block_count = content.count('#!/bin/bash')

            # Various execution markers (different variants exist)
            has_exec_markers = ('Exit code:' in content or
                                'Unable to reproduce' in content or
                                'Asking query' in content or
                                'Resetting the code' in content)

            # Some real traces are mostly repeated bash-script executions without explicit
            # "Exit code:" markers near the beginning of the file.
            return has_bash_blocks and has_timestamp_format and (has_exec_markers or bash_block_count >= 3)
        except Exception:
            return False

    def parse_file(self, file_path: Path) -> Tuple[List[Turn], Dict[str, Any]]:
        """Parse nfactorial v2 format trajectory file."""
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()

        turns = []
        turn_id = 0

        # Remove ANSI color codes (full escape sequences)
        ansi_escape = re.compile(r'\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])')
        content = ansi_escape.sub('', content)
        # Also handle the [92m style markers (without escape char)
        content = re.sub(r'\[\d+m', '', content)

        # Extract prompt (instance id from timestamp entries)
        prompt = ''
        system_prompt = ''
        instance_match = re.search(r'\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3} - ([^\s]+) - INFO -', content)
        if instance_match:
            prompt = instance_match.group(1).strip()

        # Split by timestamp pattern to get log entries
        # Format: "2024-10-04 12:35:48,653 - instance_id - INFO - content"
        timestamp_pattern = r'(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3}) - ([^\s]+) - INFO - '

        # Find all timestamp positions
        entries = []
        all_matches = list(re.finditer(timestamp_pattern, content))
        for match in all_matches:
            entries.append({
                'start': match.end(),  # Position after "INFO - "
                'match_start': match.start(),  # Position of timestamp start
                'timestamp': match.group(1),
                'instance_id': match.group(2),
            })

        # Extract content for each entry (content runs until next timestamp match start)
        for i, entry in enumerate(entries):
            if i + 1 < len(entries):
                entry['content'] = content[entry['start']:entries[i+1]['match_start']].strip()
            else:
                entry['content'] = content[entry['start']:].strip()

        current_thought = ""
        current_action = ""
        current_observation = ""

        for entry in entries:
            entry_content = entry['content']

            # Skip empty entries
            if not entry_content:
                continue

            # Check if this is a bash script (action)
            if entry_content.startswith('#!/bin/bash') or entry_content.startswith('\n#!/bin/bash'):
                # Save previous turn if we have one
                if current_action:
                    turn = Turn(
                        turn_id=turn_id,
                        thought=current_thought,
                        action=current_action,
                        observation=current_observation,
                    )
                    turn.action_type = self.classifier.classify(current_action)
                    turns.append(turn)
                    turn_id += 1

                # Extract the actual command from the bash script
                lines = entry_content.split('\n')
                for line in lines:
                    line = line.strip()
                    if line and not line.startswith('#') and 'source ' not in line and 'conda activate' not in line:
                        current_action = line
                        break
                current_thought = ""
                current_observation = ""
                continue

            # Check for exit code (usually means output follows)
            if entry_content.startswith('Exit code:'):
                parts = entry_content.split('Exit code:', 1)
                if len(parts) > 1:
                    rest = parts[1].strip()
                    output_match = re.match(r'(\d+)\s*(.*)', rest, re.DOTALL)
                    if output_match:
                        current_observation = output_match.group(2).strip()
                continue

            # Check for specific markers
            if entry_content.startswith('GOT '):
                current_observation = entry_content[4:].strip()
                continue
            if entry_content.startswith('BEFORE '):
                continue
            if entry_content.startswith('Reproduce:'):
                current_observation += f"\n{entry_content}"
                continue
            if 'Resetting the code' in entry_content:
                current_observation += "\n[Reset to original state]"
                continue
            if 'Opening directory' in entry_content:
                continue

            # Check for "Asking query" pattern (exploration)
            if 'Asking query' in entry_content:
                query_match = re.search(r'Asking query `([^`]+)` to (.*)', entry_content)
                if query_match:
                    query = query_match.group(1)
                    target = query_match.group(2)

                    if current_action:
                        turn = Turn(
                            turn_id=turn_id,
                            thought=current_thought,
                            action=current_action,
                            observation=current_observation,
                        )
                        turn.action_type = self.classifier.classify(current_action)
                        turns.append(turn)
                        turn_id += 1

                    current_thought = query
                    current_action = f"query {target}"
                    current_observation = ""
                continue

            # Check for "Result:" which is the answer to a query
            if entry_content.startswith('Result:'):
                current_observation = entry_content[7:].strip()
                continue

            # Check for "Unable to reproduce" pattern
            if 'Unable to reproduce' in entry_content:
                current_observation += f"\n{entry_content}"
                continue

            # Otherwise treat as observation/output
            if current_action and not current_observation:
                current_observation = entry_content

        # Save last turn
        if current_action:
            turn = Turn(
                turn_id=turn_id,
                thought=current_thought,
                action=current_action,
                observation=current_observation,
            )
            turn.action_type = self.classifier.classify(current_action)
            turns.append(turn)

        return turns, {
            'format_type': self.format_type,
            'exit_status': '',
            'patch': '',
            'prompt': prompt,
            'system_prompt': system_prompt,
        }

"""
Parser for EPAM AI Run format trajectories in .log text format.

Handles: 20240820_epam-ai-run-gpt-4o, etc.
Format: Text logs with LangChain AgentExecutor output, ANSI colors, and metadata headers.
"""

import re
import json
from pathlib import Path
from typing import List, Dict, Any, Tuple

from .base import BaseParser, Turn, ActionType


class EPAMLogParser(BaseParser):
    """Parser for EPAM AI Run text log trajectory format."""

    format_type = "epam_log"

    def can_parse(self, file_path: Path, data: Any = None) -> bool:
        """Check if file is EPAM text log format."""
        if file_path.suffix != '.log':
            return False

        try:
            with open(file_path, 'r', encoding='utf-8', errors='replace') as f:
                content = f.read(5000)

            # Check for EPAM metadata headers or AgentExecutor markers
            return (
                'Timestamp:' in content and 'Level: INFO | UUID:' in content
            ) or (
                'Entering new AgentExecutor chain...' in content
            )
        except Exception:
            return False

    def parse_file(self, file_path: Path) -> Tuple[List[Turn], Dict[str, Any]]:
        """Parse EPAM text log format trajectory file."""
        with open(file_path, 'r', encoding='utf-8', errors='replace') as f:
            content = f.read()

        turns = []
        turn_id = 0

        prompt = ""
        # Look for agent_request= and capture everything until the end of the line (ignoring commas inside)
        request_match = re.search(r'agent_request=(.*?)(?=\r?\n|$)', content)
        if request_match:
            prompt = request_match.group(1).strip()
            # In some rare formats, multiple kwargs are comma-separated on one line.
            # If so, we only strip trailing commas if they are clearly dangling, but we don't truncate early.
            if prompt.endswith(','):
                prompt = prompt[:-1].strip()

        # 2. Extract turns from AgentExecutor output
        # Format:
        # Invoking: `tool_name` with `args`
        # [observation]

        # Split by "Invoking: "
        parts = re.split(r'Invoking: `([^`]+)` with `([^`]+)`', content)
        # parts[0] is everything before first action (includes thoughts if any)
        # then triplets: (tool_name, args, following_content)

        last_observation = ""

        # First part might have initial thought
        initial_thought_match = re.search(r'AgentExecutor chain\.\.\.[\x1b\[\d;m]*\s*(.*?)$', parts[0], re.DOTALL)
        current_thought = initial_thought_match.group(1).strip() if initial_thought_match else ""

        for i in range(1, len(parts), 3):
            tool_name = parts[i]
            tool_args = parts[i+1]
            following = parts[i+2]

            # Action is tool_name + args
            action = f"{tool_name}({tool_args})"

            # Extract observation from "following" (until next "Invoking:" or "AgentExecutor chain" markers)
            # Remove ANSI color codes first
            following_clean = re.sub(r'\x1b\[[0-9;]*[mG]', '', following)

            # Observation ends when another thought or action starts
            # Usually observation is wrapped in color blocks. We'll take everything up to "Invoking"
            # or "Finished chain" or "responded: "
            obs_match = re.split(r'responded: |> Finished chain|Invoking:', following_clean)
            observation = obs_match[0].strip()

            # If there's a "responded: " section, it might contain the next thought or final answer
            thought = ""
            if len(obs_match) > 1 and "responded:" in following_clean:
                thought = obs_match[1].strip()

            turn = Turn(
                turn_id=turn_id,
                input=last_observation,
                thought=current_thought,
                action=action,
                observation=observation,
            )
            turn.action_type = self.classifier.classify(action)
            turns.append(turn)

            turn_id += 1
            last_observation = observation
            current_thought = thought # Next turn starts with this thought if available

        return turns, {
            'format_type': self.format_type,
            'prompt': prompt,
            'exit_status': 'submitted' if '> Finished chain' in content else 'error'
        }
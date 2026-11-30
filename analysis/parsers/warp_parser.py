"""
Parser for Warp debug conversation transcripts.

Handles: 20250623_warp, 20250901_warp
"""

import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

from .base import BaseParser, Turn


class WarpParser(BaseParser):
    """Parser for Warp conversation debug logs."""

    format_type = "warp"

    COMPATIBLE_MODELS = ["warp"]

    def can_parse(self, file_path: Path, data: Any = None) -> bool:
        if file_path.suffix != ".txt":
            return False

        try:
            with open(file_path, "r", encoding="utf-8", errors="replace") as f:
                content = f.read(4000)
        except OSError:
            return False

        return "Conversation Debug Info" in content and ("ActionResult:" in content or "--- Exchange" in content)

    def parse_file(self, file_path: Path) -> Tuple[List[Turn], Dict[str, Any]]:
        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            content = f.read()

        prompt = ""
        prompt_match = re.search(r"(?s)UserQuery:\s*(.*?)\n\nOutput:", content)
        if prompt_match:
            prompt = prompt_match.group(1).strip()

        turns: List[Turn] = []
        exchanges = re.split(r"\n--- Exchange \d+[^\n]*---\n", content)
        turn_id = 0
        last_observation = ""

        for exchange in exchanges:
            action_match = re.search(
                r"(?m)^Message \d+: Action: ([A-Za-z_]+): (.+)$",
                exchange,
            )
            if not action_match:
                continue

            tool_name = action_match.group(1).strip()
            action_body = action_match.group(2).strip()
            response_match = re.search(r"(?s)Output:\n\n(.*?)(?:\nInput:|\Z)", exchange)
            response = response_match.group(1).strip() if response_match else ""
            thought = re.sub(
                r"(?s)^.*?Message \d+: Action: .*?$",
                "",
                response,
            ).strip() or response

            observation = ""
            obs_match = re.search(r"(?s)Input:\n\nActionResult:\s*(.*?)(?:\n\nOutput:|\Z)", exchange)
            if obs_match:
                observation = obs_match.group(1).strip()

            action = self._normalize_action(tool_name, action_body)
            turn = Turn(
                turn_id=turn_id,
                input=last_observation,
                response=response,
                thought=thought,
                action=action,
                observation=observation,
            )
            turn.action_type = self.classifier.classify(action)
            turns.append(turn)
            turn_id += 1
            last_observation = observation

        return turns, {
            "format_type": self.format_type,
            "prompt": prompt,
            "system_prompt": "",
            "exit_status": "",
            "patch": "",
        }

    def _normalize_action(self, tool_name: str, action_body: str) -> str:
        if tool_name == "RequestCommandOutput":
            cmd = action_body.split(" (read_only:", 1)[0].strip()
            return cmd
        if tool_name == "ReadFiles":
            return f"view {action_body.strip()}"
        if tool_name == "Grep":
            return f"grep {action_body.strip()}"
        if tool_name == "RequestFileEdits":
            return "edit_file"
        return f"{tool_name}: {action_body}"

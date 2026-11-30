"""
Parser for Amazon Q Developer boxed text transcripts.

Handles: 20241202/20250405 Amazon Q Developer Agent runs stored as .txt files.
"""

import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

from .base import BaseParser, Turn


class AmazonQParser(BaseParser):
    """Parser for Amazon Q Developer boxed transcript format."""

    format_type = "amazon_q"

    COMPATIBLE_MODELS = ["amazon-q-developer-agent"]

    _BOX_START = "╭─ Amazon Q Developer Agent"
    _BOX_END = "╰"

    def can_parse(self, file_path: Path, data: Any = None) -> bool:
        if file_path.suffix != ".txt":
            return False

        try:
            with open(file_path, "r", encoding="utf-8", errors="replace") as f:
                content = f.read(4000)
        except OSError:
            return False

        return self._BOX_START in content and (
            "str_replace_editor(" in content or "bash(" in content or "find(" in content
        )

    def parse_file(self, file_path: Path) -> Tuple[List[Turn], Dict[str, Any]]:
        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            content = f.read()

        boxes = self._extract_boxes(content)
        turns: List[Turn] = []
        prompt = ""
        turn_id = 0

        for box in boxes:
            response = box.strip()
            if not response:
                continue

            if not prompt:
                prompt = self._extract_prompt(box)

            thought, action = self._extract_box_action(box)
            if not action:
                continue

            turn = Turn(
                turn_id=turn_id,
                response=response,
                thought=thought,
                action=action,
                observation="",
            )
            turn.action_type = self.classifier.classify(action)
            turns.append(turn)
            turn_id += 1

        return turns, {
            "format_type": self.format_type,
            "prompt": prompt,
            "system_prompt": "",
            "exit_status": "",
            "patch": "",
        }

    def _extract_boxes(self, content: str) -> List[str]:
        boxes: List[str] = []
        current: List[str] = []
        in_box = False

        for line in content.splitlines():
            if line.startswith(self._BOX_START):
                if current:
                    boxes.append("\n".join(current))
                    current = []
                in_box = True
                continue
            if in_box and line.startswith(self._BOX_END):
                boxes.append("\n".join(current))
                current = []
                in_box = False
                continue
            if in_box:
                current.append(self._strip_box_line(line))

        if current:
            boxes.append("\n".join(current))

        return boxes

    def _strip_box_line(self, line: str) -> str:
        if line.startswith("│"):
            line = line[1:]
        if line.endswith("│"):
            line = line[:-1]
        return line.rstrip()

    def _extract_prompt(self, box: str) -> str:
        match = re.search(r"(?s)Consider the following model:.*", box)
        if match:
            return match.group(0).strip()
        return ""

    def _extract_box_action(self, box: str) -> Tuple[str, str]:
        action_match = re.search(r"(?ms)^\s*([a-z_]+)\(\s*$", box)
        if not action_match:
            return box.strip(), ""

        action_name = action_match.group(1)
        thought = box[: action_match.start()].strip()
        args_block = box[action_match.end() :]
        args = {}

        for key, value in re.findall(r'(?m)^\s*([a-z_]+)="((?:[^"\\]|\\.)*)"', args_block):
            args[key] = value.replace('\\"', '"')

        if action_name == "bash" and args.get("command"):
            action = args["command"]
        elif action_name == "str_replace_editor":
            command = args.get("command", "")
            path = args.get("path", "")
            action = f"{command} {path}".strip() if command else "str_replace_editor"
        elif action_name == "find":
            keyword = args.get("keyword", "")
            action = f"find {keyword}".strip()
        else:
            action = action_name

        return thought, action

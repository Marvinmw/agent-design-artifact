"""
Parser for Agentless format log files.

Handles: 20241028_agentless-1.5_*, 20241202_agentless-1.5_*

Format: .log files with stages:
- ### Localize to Suspicious Files / ### Model Predicted Suspicious Files
- ### Embedding Retrieval Files
- ### Localize to Related Elements
- ### localize to Edit Locations
- ### Repair Sample 1..N (typically 4)
- ### Regression Test Selection / ### Reproduction Test Generation

Each stage maps to one turn:
- Localization stages → EXPLORATION / NAVIGATION
- Repair samples → MODIFICATION (one per sample)
- Test stages → TEST
"""

import re
from pathlib import Path
from typing import List, Dict, Any, Tuple

from .base import BaseParser, Turn, ActionType


class AgentlessParser(BaseParser):
    """Parser for Agentless log format."""

    format_type = "agentless"

    COMPATIBLE_MODELS = ['agentless']

    def can_parse(self, file_path: Path, data: Any = None) -> bool:
        """Check if file is Agentless log format."""
        if file_path.suffix != '.log':
            return False

        try:
            with open(file_path, 'r', errors='replace') as f:
                content = f.read(2000)
            return (
                '### Localize' in content or
                '### Model Predicted Suspicious Files' in content or
                '### Embedding Retrieval Files' in content
            )
        except IOError:
            return False

    def _extract_section(self, content: str, start_pattern: str, end_patterns: List[str]) -> str:
        """Extract text between start_pattern and the first matching end_pattern."""
        start_match = re.search(start_pattern, content)
        if not start_match:
            return ""
        start_pos = start_match.end()

        # Find the nearest end marker
        end_pos = len(content)
        for pat in end_patterns:
            m = re.search(pat, content[start_pos:])
            if m and start_pos + m.start() < end_pos:
                end_pos = start_pos + m.start()

        return content[start_pos:end_pos].strip()

    def parse_file(self, file_path: Path) -> Tuple[List[Turn], Dict[str, Any]]:
        """Parse Agentless log file."""
        try:
            with open(file_path, 'r', errors='replace') as f:
                content = f.read()
        except IOError:
            return [], {'format_type': self.format_type}

        turns = []
        turn_id = 0

        # Section boundary markers (order they appear in the log)
        section_markers = [
            r'### Localize to Suspicious Files',
            r'### Model Predicted Suspicious Files',
            r'### Model Predicted Irrelevant Folders',
            r'### Embedding Retrieval Files',
            r'### Localize to Related Elements',
            r'### localize to Edit Locations',
            r'### Repair Sample \d+',
            r'### Regression Test Selection',
            r'### Reproduction Test Generation',
        ]
        end_patterns = section_markers + [r'\Z']

        # --- Stage 1: Localization (Suspicious Files) ---
        localize_text = self._extract_section(
            content,
            r'### Model Predicted Suspicious Files',
            [r'### Embedding Retrieval', r'### Model Predicted Irrelevant',
             r'### Localize to Related', r'### localize to Edit', r'### Repair Sample']
        )
        if localize_text:
            # Extract mentioned file paths
            files = re.findall(r'[\w/]+\.py', localize_text[:2000])
            unique_files = list(dict.fromkeys(files))[:10]
            turn = Turn(
                turn_id=turn_id,
                thought="Localizing suspicious files via LLM prediction",
                action="localize_suspicious_files",
                observation=f"Predicted {len(unique_files)} suspicious files: {', '.join(unique_files[:5])}{'...' if len(unique_files) > 5 else ''}",
                response=localize_text[:3000],
            )
            turn.action_type = ActionType.EXPLORATION
            turns.append(turn)
            turn_id += 1

        # --- Stage 2: Embedding Retrieval ---
        retrieval_text = self._extract_section(
            content,
            r'### Embedding Retrieval Files',
            [r'### Localize to Related', r'### localize to Edit', r'### Repair Sample']
        )
        if retrieval_text:
            turn = Turn(
                turn_id=turn_id,
                thought="Retrieving relevant code via embedding search",
                action="retrieve_context",
                observation="Retrieved code context from embedding search",
                response=retrieval_text[:3000],
            )
            turn.action_type = ActionType.EXPLORATION
            turns.append(turn)
            turn_id += 1

        # --- Stage 3: Localize to Related Elements ---
        related_text = self._extract_section(
            content,
            r'### Localize to Related Elements',
            [r'### localize to Edit', r'### Repair Sample']
        )
        if related_text:
            turn = Turn(
                turn_id=turn_id,
                thought="Localizing related code elements (classes, functions)",
                action="localize_related_elements",
                observation="Identified related code elements for modification",
                response=related_text[:3000],
            )
            turn.action_type = ActionType.EXPLORATION
            turns.append(turn)
            turn_id += 1

        # --- Stage 4: Localize to Edit Locations ---
        edit_loc_text = self._extract_section(
            content,
            r'### localize to Edit Locations',
            [r'### Repair Sample']
        )
        if edit_loc_text:
            turn = Turn(
                turn_id=turn_id,
                thought="Pinpointing exact edit locations within files",
                action="localize_edit_locations",
                observation="Determined specific edit locations",
                response=edit_loc_text[:3000],
            )
            turn.action_type = ActionType.NAVIGATION
            turns.append(turn)
            turn_id += 1

        # --- Stage 5: Repair Samples (typically 4) ---
        repair_pattern = re.compile(r'### Repair Sample (\d+)')
        repair_matches = list(repair_pattern.finditer(content))
        for i, match in enumerate(repair_matches):
            sample_num = match.group(1)
            start_pos = match.end()

            # Find end of this repair sample
            if i + 1 < len(repair_matches):
                end_pos = repair_matches[i + 1].start()
            else:
                # End at test section or EOF
                next_section = re.search(
                    r'### Regression Test|### Reproduction Test',
                    content[start_pos:]
                )
                end_pos = start_pos + next_section.start() if next_section else len(content)

            repair_text = content[start_pos:end_pos].strip()

            # Extract SEARCH/REPLACE patches from this sample
            patches = re.findall(
                r'<<<<<<< SEARCH.*?>>>>>>> REPLACE',
                repair_text, re.DOTALL
            )
            # Also check for diff --git patches
            diffs = re.findall(r'diff --git.*?(?=diff --git|$)', repair_text, re.DOTALL)

            patch_desc = f"{len(patches)} SEARCH/REPLACE edits" if patches else (
                f"{len(diffs)} diff patches" if diffs else "patch generation attempt"
            )

            turn = Turn(
                turn_id=turn_id,
                thought=f"Generating repair candidate (sample {sample_num})",
                action=f"generate_patch_sample_{sample_num}",
                observation=patch_desc,
                response=repair_text[:3000],
            )
            turn.action_type = ActionType.MODIFICATION
            turns.append(turn)
            turn_id += 1

        # --- Stage 6: Test Generation ---
        # Regression Test Selection
        regression_text = self._extract_section(
            content,
            r'### Regression Test Selection',
            [r'### Reproduction Test Generation', r'\Z']
        )
        if regression_text:
            turn = Turn(
                turn_id=turn_id,
                thought="Selecting regression tests",
                action="select_regression_tests",
                observation="Selected regression tests for validation",
                response=regression_text[:3000],
            )
            turn.action_type = ActionType.TEST
            turns.append(turn)
            turn_id += 1

        # Reproduction Test Generation
        repro_text = self._extract_section(
            content,
            r'### Reproduction Test Generation',
            [r'\Z']
        )
        if repro_text:
            turn = Turn(
                turn_id=turn_id,
                thought="Generating reproduction test",
                action="generate_reproduction_test",
                observation="Generated reproduction test case",
                response=repro_text[:3000],
            )
            turn.action_type = ActionType.TEST
            turns.append(turn)
            turn_id += 1

        # Extract final patch
        patch = ""
        # Look for the chosen patch (typically from Repair Sample 1)
        final_patch = re.search(r'diff --git[^\n]*\n.*?(?=\n2\d{3}-\d{2}-\d{2}|$)', content, re.DOTALL)
        if final_patch:
            patch = final_patch.group(0)

        # Extract prompt (issue description at the top)
        prompt = ""
        prompt_match = re.search(r'(?:^|\n)(.*?)(?=### Localize)', content, re.DOTALL)
        if prompt_match:
            prompt = prompt_match.group(1).strip()

        return turns, {
            'format_type': self.format_type,
            'exit_status': 'submitted' if patch or repair_matches else '',
            'patch': patch if patch else '',
            'prompt': prompt,
            'system_prompt': '',
        }

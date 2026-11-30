"""
Parser for Qodo Command agent format trajectories.

Handles: 20250715_qodo_command

Format: .txt files with tool calls structured as:
  - Used tool: <tool_name>
    param: value
    ...

    ✓ Success: <output>
  or
    ✗ Error ...: <message>

Interleaved with free-text LLM reasoning (thought) between tool calls.
"""

import re
from pathlib import Path
from typing import List, Dict, Any, Tuple

from .base import BaseParser, Turn, ActionType


class QodoParser(BaseParser):
    """Parser for Qodo Command agent trajectory format."""

    format_type = "qodo_command"

    COMPATIBLE_MODELS = ['qodo_command', 'qodo']

    # Map Qodo tool names to action classification
    TOOL_CLASSIFICATION = {
        # Exploration tools
        'list_allowed_directories': ActionType.EXPLORATION,
        'directory_tree': ActionType.EXPLORATION,
        'read_file': ActionType.EXPLORATION,
        'read_multiple_files': ActionType.EXPLORATION,
        'search_files': ActionType.EXPLORATION,
        'search_string': ActionType.EXPLORATION,
        'find_files': ActionType.EXPLORATION,
        'list_files': ActionType.EXPLORATION,
        'list_directory': ActionType.EXPLORATION,
        'ripgrep_search': ActionType.EXPLORATION,
        'get_file_info': ActionType.EXPLORATION,
        # Modification tools
        'write_file': ActionType.MODIFICATION,
        'edit_file': ActionType.MODIFICATION,
        'create_file': ActionType.MODIFICATION,
        'delete_file': ActionType.MODIFICATION,
        'delete_multiple_files': ActionType.MODIFICATION,
        'create_directory': ActionType.MODIFICATION,
        'move_file': ActionType.MODIFICATION,
        # Test / execution tools
        'run_command': ActionType.TEST,
        # Utility / reasoning tools
        'sequentialthinking': ActionType.UTILITY,
        'sequential_thinking': ActionType.UTILITY,
        'complete': ActionType.UTILITY,
    }

    def can_parse(self, file_path: Path, data: Any = None) -> bool:
        """Check if file is Qodo Command format."""
        if file_path.suffix != '.txt':
            return False

        try:
            with open(file_path, 'r', encoding='utf-8', errors='replace') as f:
                first_content = f.read(8000)

            # Qodo format: starts with a task progress report, has "- Used tool:" lines
            has_tool_marker = '- Used tool:' in first_content
            has_progress = 'Task Progress Report' in first_content or 'Progress:' in first_content
            has_success = '\u2713 Success:' in first_content or '✓ Success:' in first_content

            return has_tool_marker and (has_progress or has_success)
        except Exception:
            return False

    def parse_file(self, file_path: Path) -> Tuple[List[Turn], Dict[str, Any]]:
        """Parse Qodo Command format trajectory file."""
        with open(file_path, 'r', encoding='utf-8', errors='replace') as f:
            content = f.read()

        turns = []
        turn_id = 0
        prompt = ""
        exit_status = ""

        # Extract prompt: everything before the first "- Used tool:" line
        first_tool_match = re.search(r'^- Used tool:', content, re.MULTILINE)
        if first_tool_match:
            prompt = content[:first_tool_match.start()].strip()

        # Split into tool-call blocks.
        # Each block starts with "- Used tool: <name>" and includes params + output.
        # Text between blocks is the LLM's reasoning (thought for the next turn).
        tool_pattern = re.compile(
            r'^- Used tool:\s*(.+?)$',
            re.MULTILINE
        )

        tool_matches = list(tool_pattern.finditer(content))

        for i, match in enumerate(tool_matches):
            tool_name = match.group(1).strip()

            # Determine the block end (start of next tool call or end of file)
            block_start = match.start()
            if i + 1 < len(tool_matches):
                block_end = tool_matches[i + 1].start()
            else:
                block_end = len(content)

            block = content[block_start:block_end]

            # Extract thought: text between previous tool output and this tool call
            thought_text = ""
            if i == 0:
                # For first tool call, thought is text between prompt end and tool call
                pre_tool = content[:block_start]
                progress_end = re.search(
                    r'(?:^[A-Z].*?(?:Let me|I\'ll|I will|First|Now))',
                    pre_tool,
                    re.MULTILINE
                )
                if progress_end:
                    thought_text = pre_tool[progress_end.start():].strip()
                    thought_text = re.sub(r'^#.*$', '', thought_text, flags=re.MULTILINE).strip()
            else:
                # Find text after the previous tool's output (after ✓/✗ block)
                prev_block = content[tool_matches[i - 1].start():block_start]
                last_result = None
                for rm in re.finditer(r'(?:✓ Success:|✗ Error[^:]*:)', prev_block):
                    last_result = rm
                if last_result:
                    result_start_in_prev = last_result.end()
                    abs_result_start = tool_matches[i - 1].start() + result_start_in_prev
                    thought_text = content[abs_result_start:block_start].strip()
                else:
                    thought_text = ""

            # Extract parameters from the tool call block
            params = self._extract_params(block, tool_name)

            # Extract observation (success/error output)
            observation, is_error = self._extract_observation(block)

            # Build action string
            action = self._build_action_string(tool_name, params)

            # Classify the action
            action_type = self._classify_tool(tool_name, params, action)

            # Check for run_command: re-classify based on command content
            if tool_name == 'run_command' and 'command' in params:
                cmd = params['command']
                # Strip wrapping like '/bin/bash -c "cd /testbed && ..."'
                inner = re.sub(r'^/bin/bash\s+-c\s+["\']', '', cmd)
                inner = re.sub(r'["\']$', '', inner)
                inner = re.sub(r'^cd\s+\S+\s*&&\s*', '', inner)
                classified = self.classifier.classify(inner.strip())
                if classified != ActionType.UNKNOWN:
                    action_type = classified

            turn = Turn(
                turn_id=turn_id,
                thought=thought_text.strip() if isinstance(thought_text, str) else "",
                action=action,
                observation=observation[:2000] if observation else "",
                action_type=action_type,
            )
            turns.append(turn)
            turn_id += 1

        # Determine exit status
        if tool_matches:
            last_tool = tool_matches[-1].group(1).strip()
            if last_tool == 'complete':
                exit_status = 'submitted'
            last_block = content[tool_matches[-1].start():]
            if '✗ Error' in last_block and last_tool != 'complete':
                exit_status = 'error'

        return turns, {
            'format_type': self.format_type,
            'exit_status': exit_status,
            'patch': '',
            'prompt': prompt[:2000] if prompt else '',
            'system_prompt': '',
        }

    def _extract_params(self, block: str, tool_name: str) -> Dict[str, str]:
        """Extract parameter key-value pairs from a tool call block.

        Parameters appear as indented lines after "- Used tool: <name>":
          param_name: value
        They end at the first ✓ Success or ✗ Error line.
        """
        params = {}

        # Get lines after the tool header, before result
        lines = block.split('\n')
        current_key = None
        current_value_lines = []

        for line in lines[1:]:  # skip the "- Used tool:" line
            stripped = line.strip()

            # Stop at result markers
            if stripped.startswith('✓ Success:') or stripped.startswith('✗ Error'):
                break

            if not stripped:
                # Blank line might separate params, but could be within multiline value
                if current_key:
                    current_value_lines.append('')
                continue

            # Check for parameter pattern: "  key: value"
            param_match = re.match(r'^  (\w[\w_]*)\s*:\s*(.*)', line)
            if param_match:
                # Save previous parameter
                if current_key:
                    params[current_key] = '\n'.join(current_value_lines).strip()
                current_key = param_match.group(1)
                current_value_lines = [param_match.group(2)]
            elif current_key and (line.startswith('    ') or line.startswith('\t')):
                # Continuation of multiline value
                current_value_lines.append(stripped)
            elif current_key:
                current_value_lines.append(stripped)

        # Save last parameter
        if current_key:
            params[current_key] = '\n'.join(current_value_lines).strip()

        return params

    def _extract_observation(self, block: str) -> Tuple[str, bool]:
        """Extract the observation (tool output) from a block.

        Returns (observation_text, is_error).
        """
        # Look for success marker
        success_match = re.search(r'✓ Success:\s*(.*)', block, re.DOTALL)
        if success_match:
            obs = success_match.group(1).strip()
            return obs, False

        # Look for error marker
        error_match = re.search(r'✗ Error[^:]*:\s*(.*)', block, re.DOTALL)
        if error_match:
            obs = error_match.group(1).strip()
            return obs, True

        return "", False

    def _build_action_string(self, tool_name: str, params: Dict[str, str]) -> str:
        """Build a representative action string from tool name and params."""
        if tool_name == 'run_command':
            cmd = params.get('command', '')
            if cmd:
                return cmd
            return 'run_command'

        if tool_name in ('read_file', 'read_multiple_files'):
            path = params.get('path', params.get('paths', ''))
            return f"read_file {path}" if path else 'read_file'

        if tool_name == 'write_file':
            path = params.get('path', '')
            return f"write_file {path}" if path else 'write_file'

        if tool_name == 'edit_file':
            path = params.get('path', '')
            return f"edit_file {path}" if path else 'edit_file'

        if tool_name == 'search_files':
            pattern = params.get('pattern', '')
            path = params.get('path', '')
            return f"search_files {pattern} {path}".strip()

        if tool_name == 'directory_tree':
            path = params.get('path', '')
            return f"directory_tree {path}" if path else 'directory_tree'

        if tool_name == 'delete_file':
            path = params.get('path', '')
            return f"delete_file {path}" if path else 'delete_file'

        if tool_name == 'delete_multiple_files':
            paths = params.get('paths', '')
            return f"delete_multiple_files {paths}" if paths else 'delete_multiple_files'

        if tool_name in ('sequentialthinking', 'sequential_thinking'):
            thought = params.get('thought', '')
            return f"sequentialthinking: {thought[:100]}" if thought else 'sequentialthinking'

        return tool_name

    def _classify_tool(self, tool_name: str, params: Dict[str, str],
                       action: str) -> ActionType:
        """Classify a tool call into an action type."""
        # Direct tool name lookup
        if tool_name in self.TOOL_CLASSIFICATION:
            return self.TOOL_CLASSIFICATION[tool_name]

        # Fallback to the general classifier
        return self.classifier.classify(action)

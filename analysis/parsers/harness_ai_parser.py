"""
Parser for Harness AI agent trajectory format.

Handles: 20250731_harness_ai

Format: .txt files with multi-phase structure (Phase 1: test setup, Phase 2: task execution).
Each phase contains numbered iterations [Iteration N/M] with tool calls and results.

Tool types observed:
  - list_directory, search_files, read_file, read_file_lines -> EXPLORATION
  - write_file, replace_in_file -> MODIFICATION
  - execute_command -> classified by inner bash command via ActionClassifier
  - sequential_thinking -> UTILITY
"""

import re
from pathlib import Path
from typing import List, Dict, Any, Tuple

from .base import BaseParser, Turn, ActionType, ActionClassifier


class HarnessAIParser(BaseParser):
    """Parser for Harness AI trajectory format (.txt with [Iteration N/M] blocks)."""

    format_type = "harness_ai"

    COMPATIBLE_MODELS = ['harness_ai']

    # Map tool result types to ActionType
    TOOL_TYPE_MAP = {
        # Exploration tools
        'list_directory': ActionType.EXPLORATION,
        'search_files': ActionType.EXPLORATION,
        'read_file': ActionType.EXPLORATION,
        'read_file_lines': ActionType.EXPLORATION,
        # Modification tools
        'write_file': ActionType.MODIFICATION,
        'replace_in_file': ActionType.MODIFICATION,
        # Utility tools
        'sequential_thinking': ActionType.UTILITY,
        # execute_command is handled specially (inner bash classification)
    }

    # Regex to match iteration headers: [Iteration 1/200]
    _ITER_RE = re.compile(r'^\[Iteration\s+(\d+)/(\d+)\]\s*$')
    # Regex to match tool result markers: [Result: tool_name]
    _RESULT_RE = re.compile(r'^\[Result:\s*(\w+)\]')
    # Regex to match phase headers: === PHASE N: TITLE ===
    _PHASE_RE = re.compile(r'^===\s*PHASE\s+(\d+):\s*(.*?)\s*===\s*$')
    # Regex to match final summary / token usage
    _SUMMARY_RE = re.compile(r'^\s*(?:FINAL SUMMARY|Generating Final Summary)')
    _TOKEN_RE = re.compile(r'^\[Total token usage\s*-\s*Input:\s*([\d,]+),\s*Output:\s*([\d,]+)\]')
    # Regex for "Sending request..." separator
    _SENDING_RE = re.compile(r'^\s*Sending request\.\.\.\s*$')
    # Regex for task completed marker
    _TASK_COMPLETE_RE = re.compile(r'^\[Task completed at iteration (\d+)\]')
    # Regex for the separator line
    _SEP_RE = re.compile(r'^={50}\s*$')
    # Regex for execute_command command field extraction.
    # The text format uses unescaped quotes inside JSON string values,
    # so we use a line-based pattern: "command": "...value...",$
    _EXEC_CMD_LINE_RE = re.compile(r'^\s*"command":\s*"(.+)"[,\s]*$')

    def can_parse(self, file_path: Path, data: Any = None) -> bool:
        """Check if file is Harness AI format.

        Matches .txt files containing both [Iteration and Sending request markers.
        """
        if file_path.suffix != '.txt':
            return False

        try:
            with open(file_path, encoding='utf-8', errors='replace') as f:
                # Read first 5000 chars to check signatures
                head = f.read(5000)
        except IOError:
            return False

        return '[Iteration ' in head and 'Sending request' in head

    def parse_file(self, file_path: Path) -> Tuple[List[Turn], Dict[str, Any]]:
        """Parse a Harness AI .txt trajectory file.

        Returns:
            Tuple of (list of Turn objects, metadata dict)
        """
        with open(file_path, encoding='utf-8', errors='replace') as f:
            lines = f.readlines()

        turns: List[Turn] = []
        metadata: Dict[str, Any] = {}

        # Detect phases and their line ranges
        phases = self._detect_phases(lines)
        metadata['phases'] = [p['name'] for p in phases]

        # Track total tokens across phases
        total_input_tokens = 0
        total_output_tokens = 0

        # Parse iterations across all phases
        global_turn_id = 0
        for phase in phases:
            phase_name = phase['name']
            phase_start = phase['start']
            phase_end = phase['end']

            # Find all iterations in this phase
            iterations = self._find_iterations(lines, phase_start, phase_end)

            for it in iterations:
                turn = self._parse_iteration(
                    lines, it['start'], it['end'],
                    global_turn_id, phase_name
                )
                if turn is not None:
                    turns.append(turn)
                    global_turn_id += 1

            # Extract token usage for this phase
            input_tok, output_tok = self._extract_token_usage(
                lines, phase_start, phase_end
            )
            total_input_tokens += input_tok
            total_output_tokens += output_tok

        # Extract prompt from Phase 2 "Processing task:" block
        prompt = self._extract_prompt(lines, phases)
        metadata['prompt'] = prompt

        if total_input_tokens > 0:
            metadata['input_tokens'] = total_input_tokens
        if total_output_tokens > 0:
            metadata['output_tokens'] = total_output_tokens

        # Detect exit status
        metadata['exit_status'] = self._detect_exit_status(lines)

        return turns, metadata

    def _detect_phases(self, lines: List[str]) -> List[Dict[str, Any]]:
        """Detect phase boundaries in the file."""
        phases = []
        for i, line in enumerate(lines):
            m = self._PHASE_RE.match(line.strip())
            if m:
                phase_num = int(m.group(1))
                phase_title = m.group(2).strip()
                phases.append({
                    'num': phase_num,
                    'name': f"phase_{phase_num}_{phase_title.lower().replace(' ', '_')}",
                    'start': i,
                    'end': len(lines),  # will be adjusted below
                })

        # Adjust end boundaries: each phase ends where the next begins
        for idx in range(len(phases) - 1):
            phases[idx]['end'] = phases[idx + 1]['start']

        # If no phases found, treat entire file as one phase
        if not phases:
            phases = [{'num': 0, 'name': 'main', 'start': 0, 'end': len(lines)}]

        return phases

    def _find_iterations(self, lines: List[str], start: int, end: int) -> List[Dict[str, int]]:
        """Find iteration block boundaries within a line range."""
        iterations = []
        for i in range(start, end):
            m = self._ITER_RE.match(lines[i].strip())
            if m:
                iterations.append({
                    'iter_num': int(m.group(1)),
                    'iter_max': int(m.group(2)),
                    'start': i,
                    'end': end,  # adjusted below
                })

        # Adjust end boundaries
        for idx in range(len(iterations) - 1):
            iterations[idx]['end'] = iterations[idx + 1]['start']

        # Also clip final iteration at FINAL SUMMARY or Task completed markers
        for it in iterations:
            for i in range(it['start'], it['end']):
                stripped = lines[i].strip()
                if self._SUMMARY_RE.search(stripped) or self._TASK_COMPLETE_RE.match(stripped):
                    it['end'] = i
                    break

        return iterations

    def _parse_iteration(self, lines: List[str], start: int, end: int,
                          turn_id: int, phase_name: str) -> Turn:
        """Parse a single iteration block into a Turn.

        Structure of an iteration:
          [Iteration N/M]
          ==================================================
                          Sending request...
          ==================================================
          <AI thought/response text>
          [Analyzing...]
          [Result: tool_name]
          { ... JSON result ... }
        """
        # Collect the AI response text (thought) between "Sending request..."
        # and the first [Result:] or [Analyzing...] marker
        thought_lines = []
        action_lines = []
        observation_lines = []
        tool_type = None

        # State machine
        state = 'pre_send'  # pre_send -> thought -> result -> observation
        sending_seen = False

        for i in range(start, end):
            stripped = lines[i].strip()

            if state == 'pre_send':
                if self._SENDING_RE.match(stripped):
                    sending_seen = True
                    state = 'skip_sep'
                continue

            if state == 'skip_sep':
                # Skip the separator line after "Sending request..."
                if self._SEP_RE.match(stripped):
                    state = 'thought'
                    continue
                # If no separator, go straight to thought
                state = 'thought'
                # fall through

            if state == 'thought':
                # Check for [Analyzing...] or [Result:] transition
                if stripped == '[Analyzing...]':
                    state = 'result'
                    continue
                result_m = self._RESULT_RE.match(stripped)
                if result_m:
                    tool_type = result_m.group(1)
                    state = 'observation'
                    continue
                thought_lines.append(lines[i].rstrip())
                continue

            if state == 'result':
                result_m = self._RESULT_RE.match(stripped)
                if result_m:
                    tool_type = result_m.group(1)
                    state = 'observation'
                    continue
                # Content between [Analyzing...] and [Result:] is tool call
                # arguments (e.g., sequential_thinking reasoning). Append to
                # thought so the reasoning context is preserved.
                if stripped:
                    thought_lines.append(lines[i].rstrip())
                continue

            if state == 'observation':
                # Check for another [Result:] (multi-tool call within same iteration)
                result_m = self._RESULT_RE.match(stripped)
                if result_m:
                    # Overwrite tool_type with the latest one
                    tool_type = result_m.group(1)
                    observation_lines = []  # reset for new result
                    continue
                observation_lines.append(lines[i].rstrip())
                continue

        if not sending_seen:
            # No "Sending request..." found; this is not a real iteration
            return None

        thought = '\n'.join(thought_lines).strip()
        observation = '\n'.join(observation_lines).strip()

        # Build action string from tool type
        action = self._build_action(tool_type, thought, observation)

        # Classify the action
        action_type = self._classify_tool(tool_type, action, observation)

        return Turn(
            turn_id=turn_id,
            thought=thought[:2000],  # Cap thought length
            action=action[:2000],
            observation=observation[:2000],
            action_type=action_type,
            agent_phase=phase_name,
        )

    def _build_action(self, tool_type: str, thought: str,
                       observation: str) -> str:
        """Build a representative action string from the tool type and context."""
        if not tool_type:
            # No tool call in this iteration; use thought as action hint
            return thought[:200] if thought else ''

        if tool_type == 'execute_command':
            # Try to extract the actual command from the observation JSON
            cmd = self._extract_bash_command(observation)
            if cmd:
                return cmd
            return 'execute_command'

        if tool_type == 'write_file':
            # Extract file_path from observation JSON
            path = self._extract_json_field(observation, 'file_path')
            if path:
                return f'write_file {path}'
            return 'write_file'

        if tool_type == 'replace_in_file':
            path = self._extract_json_field(observation, 'file_path')
            if path:
                return f'replace_in_file {path}'
            return 'replace_in_file'

        if tool_type == 'read_file':
            path = self._extract_json_field(observation, 'file_path')
            if path:
                return f'read_file {path}'
            return 'read_file'

        if tool_type == 'read_file_lines':
            path = self._extract_json_field(observation, 'file_path')
            if path:
                return f'read_file_lines {path}'
            return 'read_file_lines'

        if tool_type == 'list_directory':
            directory = self._extract_json_field(observation, 'directory')
            if directory:
                return f'list_directory {directory}'
            return 'list_directory'

        if tool_type == 'search_files':
            query = self._extract_json_field(observation, 'query')
            if query:
                return f'search_files {query}'
            return 'search_files'

        if tool_type == 'sequential_thinking':
            return 'sequential_thinking'

        # Fallback: use tool type as action
        return tool_type

    def _classify_tool(self, tool_type: str, action: str,
                        observation: str) -> ActionType:
        """Classify the tool call into an ActionType."""
        if not tool_type:
            # No tool call; treat as utility (thinking-only iteration)
            return ActionType.UTILITY

        # Direct mapping for known tools
        if tool_type in self.TOOL_TYPE_MAP:
            return self.TOOL_TYPE_MAP[tool_type]

        # execute_command: classify by inner bash command
        if tool_type == 'execute_command':
            cmd = self._extract_bash_command(observation)
            if cmd:
                result = ActionClassifier.classify(cmd)
                if result != ActionType.UNKNOWN:
                    return result
            return ActionType.UTILITY

        # Unknown tool type: try ActionClassifier on the action string
        result = ActionClassifier.classify(action)
        if result != ActionType.UNKNOWN:
            return result

        return ActionType.UNKNOWN

    def _extract_bash_command(self, observation: str) -> str:
        """Extract the bash command from an execute_command result JSON.

        The observation contains pseudo-JSON with unescaped quotes inside values,
        so we use line-based extraction rather than JSON parsing.
        The command field contains: docker exec <hash> /bin/bash -l -c "ACTUAL_CMD"
        We extract ACTUAL_CMD.
        """
        for line in observation.splitlines():
            m = self._EXEC_CMD_LINE_RE.match(line)
            if m:
                full_cmd = m.group(1)
                # Extract inner command from docker exec ... /bin/bash -l -c "CMD"
                bash_m = re.search(
                    r'/bin/(?:ba)?sh\s+(?:-\w+\s+)*"(.+)"$',
                    full_cmd
                )
                if bash_m:
                    inner = bash_m.group(1)
                    # Unescape any \" sequences inside
                    inner = inner.replace('\\"', '"')
                    return inner.strip()
                # No docker wrapper -- return the full command
                return full_cmd.strip()
        return ''

    def _extract_json_field(self, text: str, field: str) -> str:
        """Extract a JSON field value from text using regex (avoids full JSON parse
        on potentially truncated data)."""
        pattern = rf'"{field}":\s*"((?:[^"\\]|\\.)*)"'
        m = re.search(pattern, text)
        if m:
            return m.group(1).replace('\\"', '"').replace('\\\\', '\\')
        return ''

    def _extract_prompt(self, lines: List[str],
                         phases: List[Dict[str, Any]]) -> str:
        """Extract the task prompt from Phase 2's Processing task: block."""
        # Find Phase 2 if it exists
        phase2_start = 0
        for p in phases:
            if p.get('num') == 2:
                phase2_start = p['start']
                break

        # Look for "Processing task:" followed by the prompt
        prompt_lines = []
        collecting = False
        for i in range(phase2_start, min(phase2_start + 200, len(lines))):
            stripped = lines[i].strip()
            if stripped.startswith('Processing task:'):
                collecting = True
                continue
            if collecting:
                # Stop at "Response" line or separator before it
                if stripped == 'Response':
                    break
                if self._SEP_RE.match(stripped):
                    # Check if next non-blank line is "Response"
                    for j in range(i + 1, min(i + 3, len(lines))):
                        nxt = lines[j].strip()
                        if nxt == 'Response':
                            break
                        if nxt:
                            break
                    else:
                        nxt = ''
                    if nxt == 'Response':
                        break
                if self._ITER_RE.match(stripped):
                    break
                prompt_lines.append(lines[i].rstrip())

        return '\n'.join(prompt_lines).strip()[:5000]

    def _extract_token_usage(self, lines: List[str],
                              start: int, end: int) -> Tuple[int, int]:
        """Extract token usage from [Total token usage - Input: N, Output: N]."""
        for i in range(start, end):
            m = self._TOKEN_RE.match(lines[i].strip())
            if m:
                input_tok = int(m.group(1).replace(',', ''))
                output_tok = int(m.group(2).replace(',', ''))
                return input_tok, output_tok
        return 0, 0

    def _detect_exit_status(self, lines: List[str]) -> str:
        """Detect exit status from the trajectory."""
        for line in reversed(lines[-50:]):
            stripped = line.strip()
            if self._TASK_COMPLETE_RE.match(stripped):
                return 'submitted'
            if 'TASK COMPLETE' in stripped:
                return 'submitted'
        return ''

"""
Parser for subdirectory-based trajectory formats.

Handles multiple agents that store trajectories in subdirectories:
- SAGE: trajs/<instance_id>/<instance_id>.traj.json
- Moatless: trajs/<instance_id>/trajectory.json
- JoyCode: trajs/<instance_id>/completed_trajectory.json
- livesweagent: trajs/<instance_id>/<instance_id>.traj.json
- Older Moatless: trajs/<instance_id>.json with transitions[]
"""

import json
import re
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional

from .base import BaseParser, Turn, ActionType


class SubdirParser(BaseParser):
    """Parser for subdirectory-based trajectory formats."""

    format_type = "subdir"

    # Map of filename patterns to format types
    FILE_PATTERNS = [
        ('*.traj.json', 'sage'),
        ('trajectory.json', 'moatless'),
        ('completed_trajectory.json', 'joycode'),
    ]

    def can_parse(self, file_path: Path, data: Any = None) -> bool:
        """Check if this is a subdirectory format."""
        if file_path.is_dir():
            # Check for known trajectory files
            for pattern, _ in self.FILE_PATTERNS:
                if pattern.startswith('*'):
                    if list(file_path.glob(pattern)):
                        return True
                elif (file_path / pattern).exists():
                    return True

            return False

        if file_path.suffix != '.json':
            return False

        if data is None:
            try:
                with open(file_path, encoding='utf-8', errors='replace') as f:
                    data = json.load(f)
            except (json.JSONDecodeError, IOError):
                return False

        return (
            isinstance(data, dict) and
            isinstance(data.get('transitions'), list) and
            'initial_message' in data and
            any(isinstance(t, dict) and 'name' in t for t in data['transitions'])
        )

    def _find_trajectory_file(self, dir_path: Path) -> Optional[Path]:
        """Find the trajectory file in a directory."""
        for pattern, _ in self.FILE_PATTERNS:
            if pattern.startswith('*'):
                matches = sorted(dir_path.glob(pattern))
                if matches:
                    return matches[0]
            else:
                f = dir_path / pattern
                if f.exists():
                    return f
        return None

    def parse_directory(self, dir_path: Path) -> Tuple[List[Turn], Dict[str, Any]]:
        """Parse subdirectory structure."""
        traj_file = self._find_trajectory_file(dir_path)
        if not traj_file:
            return [], {'format_type': self.format_type, 'prompt': '', 'system_prompt': ''}

        try:
            with open(traj_file, encoding='utf-8', errors='replace') as f:
                data = json.load(f)
        except (json.JSONDecodeError, IOError):
            return [], {'format_type': self.format_type, 'prompt': '', 'system_prompt': ''}

        # Detect format based on structure
        if isinstance(data, dict):
            if 'trajectory' in data:
                return self._parse_sweagent_style(data)
            elif 'nodes' in data:
                return self._parse_moatless_style(data)
            elif isinstance(data.get('root'), dict):
                return self._parse_moatless_tree_style(data)
            elif 'messages' in data:
                return self._parse_messages_style(data)
        elif isinstance(data, list):
            return self._parse_chat_style(data)

        return [], {'format_type': self.format_type, 'prompt': '', 'system_prompt': ''}

    def _parse_agentic_loop_style(self, data: Dict) -> Tuple[List[Turn], Dict[str, Any]]:
        """Parse older flat Moatless AgenticLoop trajectories."""
        turns = []
        turn_id = 0
        patch = ''

        for transition in data.get('transitions', []):
            if not isinstance(transition, dict):
                continue

            phase = str(transition.get('name', ''))
            state = transition.get('state', {}) if isinstance(transition.get('state'), dict) else {}

            for action_entry in transition.get('actions', []):
                if not isinstance(action_entry, dict):
                    continue

                action_data = action_entry.get('action', {})
                output_data = action_entry.get('output', {})
                response = json.dumps(action_entry, ensure_ascii=False)[:20000]
                thought = self._extract_agentic_thought(action_data)
                action = self._extract_agentic_action(phase, action_data, output_data, state)
                observation = self._extract_agentic_observation(output_data)

                if not action:
                    continue

                if phase == 'EditCode' and isinstance(output_data, dict):
                    patch = str(output_data.get('diff') or patch)

                turn = Turn(
                    turn_id=turn_id,
                    response=response,
                    thought=thought,
                    action=action,
                    observation=observation,
                    agent_phase=phase.lower(),
                )
                turn.action_type = self.classifier.classify(turn.action)
                turns.append(turn)
                turn_id += 1

        return turns, {
            'format_type': 'moatless',
            'exit_status': 'submitted' if patch else '',
            'patch': patch,
            'prompt': str(data.get('initial_message', '')),
            'system_prompt': '',
        }

    def _extract_agentic_thought(self, action_data: Any) -> str:
        """Extract thought/scratchpad text from a Moatless transition action."""
        if not isinstance(action_data, dict):
            return ''
        for key in ('scratch_pad', 'thoughts', 'thought'):
            value = action_data.get(key)
            if value:
                return str(value)
        nested = action_data.get('action')
        if isinstance(nested, dict):
            for key in ('thoughts', 'scratch_pad'):
                value = nested.get(key)
                if value:
                    return str(value)
        return ''

    def _extract_agentic_action(
        self,
        phase: str,
        action_data: Any,
        output_data: Any,
        state: Dict[str, Any],
    ) -> str:
        """Map AgenticLoop transitions to classifiable actions."""
        if not isinstance(action_data, dict):
            return phase.lower()

        if phase == 'SearchCode':
            requests = action_data.get('search_requests')
            if isinstance(requests, list) and requests:
                req = requests[0] if isinstance(requests[0], dict) else {}
                function_names = req.get('function_names') or []
                class_names = req.get('class_names') or []
                target = (
                    (function_names[0] if function_names else '') or
                    (class_names[0] if class_names else '') or
                    req.get('query') or
                    req.get('file_pattern', '')
                )
                target = str(target).strip()
                return f"search {target}".strip()

            target = (
                action_data.get('function_name') or
                action_data.get('class_name') or
                action_data.get('query') or
                action_data.get('file_pattern', '')
            )
            return f"search {str(target).strip()}".strip()

        if phase in ('IdentifyCode', 'DecideRelevance'):
            spans = action_data.get('identified_spans')
            if isinstance(spans, list) and spans:
                first = spans[0] if isinstance(spans[0], dict) else {}
                return f"inspect {str(first.get('file_path', '')).strip()}".strip()
            return 'inspect spans'

        if phase == 'PlanToCode':
            nested = action_data.get('action')
            if isinstance(nested, dict):
                file_path = nested.get('file_path') or action_data.get('file_path') or state.get('file_path', '')
                if file_path:
                    return f"plan_edit {file_path}"
            file_path = action_data.get('file_path') or state.get('file_path', '')
            return f"plan_edit {file_path}".strip() if file_path else 'plan_edit'

        if phase == 'EditCode':
            file_path = (
                action_data.get('file_path') or
                state.get('file_path') or
                self._extract_path_from_edit_content(str(action_data.get('content', '')))
            )
            return f"edit {file_path}".strip() if file_path else 'edit'

        if phase in ('RunTests', 'TestCode'):
            command = action_data.get('command') or state.get('command') or 'pytest'
            return str(command)

        return phase.lower()

    def _extract_agentic_observation(self, output_data: Any) -> str:
        """Serialize transition output into observation text."""
        if output_data is None:
            return ''
        if isinstance(output_data, str):
            return output_data
        if isinstance(output_data, dict):
            for key in ('message', 'diff', 'errors', 'lint_messages'):
                value = output_data.get(key)
                if value:
                    return str(value)
            return json.dumps(output_data, ensure_ascii=False)[:20000]
        return str(output_data)

    def _extract_path_from_edit_content(self, content: str) -> str:
        """Extract edited file path from editor content."""
        match = re.search(r'<replace>\s*(?:#\s*)?([^\n:]+(?:/[^\n:]+)+)', content)
        if match:
            return match.group(1).strip()
        return ''

    def _parse_sweagent_style(self, data: Dict) -> Tuple[List[Turn], Dict[str, Any]]:
        """Parse SWE-Agent style trajectory."""
        turns = []
        trajectory = data.get('trajectory', [])

        for i, turn_data in enumerate(trajectory):
            turn = Turn(
                turn_id=i,
                input=turn_data.get('input', ''),
                response=turn_data.get('response', ''),
                thought=turn_data.get('thought', ''),
                action=turn_data.get('action', ''),
                observation=turn_data.get('observation', ''),
            )
            turn.action_type = self.classifier.classify(turn.action)
            turns.append(turn)

        info = data.get('info', {})
        prompt = data.get('prompt', data.get('issue', ''))
        system_prompt = data.get('system_prompt', data.get('system', ''))
        # Fallback: check history messages for prompt/system_prompt
        history = data.get('history', [])
        if isinstance(history, list):
            for msg in history:
                if not isinstance(msg, dict):
                    continue
                role = msg.get('role', '')
                content = msg.get('content', '')
                if isinstance(content, list):
                    content = ' '.join(c.get('text', str(c)) if isinstance(c, dict) else str(c) for c in content)
                if role == 'system' and not system_prompt:
                    system_prompt = str(content) if content else ''
                elif role == 'user' and not prompt:
                    prompt = str(content) if content else ''
                    break
        return turns, {
            'format_type': 'sage',
            'exit_status': info.get('exit_status', ''),
            'patch': info.get('submission', ''),
            'prompt': prompt,
            'system_prompt': system_prompt,
        }

    def _parse_moatless_style(self, data: Dict) -> Tuple[List[Turn], Dict[str, Any]]:
        """Parse Moatless style trajectory with 'nodes' array."""
        turns = []
        nodes = data.get('nodes', [])
        turn_id = 0
        patch = ''

        for node in nodes:
            if not isinstance(node, dict):
                continue

            # Get thought from node
            node_thought = ''
            thoughts = node.get('thoughts', '')
            if thoughts:
                node_thought = str(thoughts)
            elif node.get('thinking_blocks'):
                for tb in node['thinking_blocks']:
                    if isinstance(tb, dict) and tb.get('thinking'):
                        node_thought = tb['thinking']
                        break

            # Older Moatless nodes store a single action/observation pair directly on the node.
            direct_action = node.get('action')
            if isinstance(direct_action, dict):
                action_str = self._extract_moatless_action(direct_action)
                if action_str:
                    observation = node.get('observation', node.get('output', ''))
                    if isinstance(observation, dict):
                        obs_text = observation.get('message', observation.get('output', str(observation)))
                        if isinstance(observation.get('diff'), str):
                            patch = observation['diff']
                    else:
                        obs_text = str(observation) if observation else ''

                    turn = Turn(
                        turn_id=turn_id,
                        thought=node_thought or str(direct_action.get('scratch_pad', '')),
                        action=action_str,
                        observation=obs_text,
                    )
                    turn.action_type = self.classifier.classify(turn.action)
                    turns.append(turn)
                    turn_id += 1

            # Newer Moatless variants store actions in action_steps.
            action_steps = node.get('action_steps', [])

            for step in action_steps:
                if isinstance(step, dict):
                    action_data = step.get('action', '')
                    obs_data = step.get('observation', '')

                    # Extract observation text
                    obs_text = ''
                    if isinstance(obs_data, dict):
                        obs_text = obs_data.get('message', obs_data.get('output', str(obs_data)))
                    elif obs_data:
                        obs_text = str(obs_data)

                    # Extract action from dict or string
                    action_str = self._extract_moatless_action(action_data)

                    if action_str:
                        turn = Turn(
                            turn_id=turn_id,
                            thought=node_thought,
                            action=action_str,
                            observation=obs_text if obs_text else '',
                        )
                        turn.action_type = self.classifier.classify(turn.action)
                        turns.append(turn)
                        turn_id += 1
                        if isinstance(obs_data, dict) and isinstance(obs_data.get('diff'), str):
                            patch = obs_data['diff']

        prompt = data.get('prompt', data.get('issue', ''))
        system_prompt = data.get('system_prompt', data.get('system', ''))
        agent_data = data.get('agent', {})
        if isinstance(agent_data, dict):
            system_prompt = system_prompt or str(agent_data.get('system_prompt', ''))
        if not prompt and nodes:
            first_message = nodes[0].get('message')
            if first_message:
                prompt = str(first_message)
        return turns, {
            'format_type': 'moatless',
            'exit_status': '',
            'patch': patch,
            'prompt': prompt,
            'system_prompt': system_prompt,
        }

    def _parse_moatless_tree_style(self, data: Dict) -> Tuple[List[Turn], Dict[str, Any]]:
        """Parse Moatless trajectories stored as a root/children tree."""
        nodes = []

        def walk(node: Dict[str, Any]) -> None:
            if not isinstance(node, dict):
                return
            nodes.append(node)
            children = node.get('children', [])
            if isinstance(children, list):
                for child in children:
                    walk(child)

        walk(data.get('root', {}))
        flat_data = {
            'nodes': nodes,
            'prompt': str(data.get('root', {}).get('user_message', '') or ''),
            'system_prompt': str((data.get('agent') or {}).get('system_prompt', '') or ''),
        }
        return self._parse_moatless_style(flat_data)

    def _extract_moatless_action(self, action_data) -> str:
        """Extract a classifiable action string from Moatless action data."""
        if isinstance(action_data, str):
            return action_data

        if not isinstance(action_data, dict):
            return str(action_data)[:200] if action_data else ''

        # Moatless actions have an action_args_class that tells us the type
        args_class = action_data.get('action_args_class', '')

        # Map action_args_class to recognizable action strings
        if 'ListFiles' in args_class:
            directory = action_data.get('directory', '/')
            return f"ls {directory}" if directory else 'ls'
        elif 'ViewCode' in args_class or 'ReadFile' in args_class:
            path = action_data.get('file_path', action_data.get('path', ''))
            return f"cat {path}" if path else 'read_file'
        elif 'SearchCode' in args_class or 'GrepTool' in args_class:
            query = action_data.get('query', action_data.get('pattern', ''))
            return f"grep {query}" if query else 'search'
        elif 'FindClass' in args_class or 'FindFunction' in args_class:
            name = action_data.get('class_name', action_data.get('function_name', ''))
            return f"search {name}" if name else 'search'
        elif 'CreateFile' in args_class:
            path = action_data.get('file_path', '')
            return f"create {path}" if path else 'create_file'
        elif 'StringReplace' in args_class:
            path = action_data.get('path', '')
            return f"str_replace {path}" if path else 'str_replace'
        elif 'EditCode' in args_class or 'ApplyChange' in args_class:
            path = action_data.get('file_path', action_data.get('path', ''))
            return f"edit {path}" if path else 'edit_file'
        elif 'RunTests' in args_class:
            return f"pytest {action_data.get('test_files', '')}"
        elif 'RunCommand' in args_class or 'Bash' in args_class:
            cmd = action_data.get('command', '')
            return cmd if cmd else 'bash'
        elif 'Finish' in args_class or 'Submit' in args_class:
            return 'submit'
        elif 'Reject' in args_class:
            return 'exit'

        # Fallback: check for common keys
        if 'command' in action_data:
            return action_data['command']
        if 'file_path' in action_data:
            return f"view {action_data['file_path']}"

        return str(action_data)[:200]

    def _parse_messages_style(self, data: Dict) -> Tuple[List[Turn], Dict[str, Any]]:
        """Parse messages-based format."""
        turns = []
        messages = data.get('messages', [])
        turn_id = 0
        current_thought = ""
        current_action = ""
        current_response = ""
        current_input = ""
        system_prompt = ""

        for msg in messages:
            role = msg.get('role', '')
            content = msg.get('content', '')

            if isinstance(content, list):
                content = ' '.join(c.get('text', str(c)) if isinstance(c, dict) else str(c) for c in content)

            if role == 'system' and not system_prompt:
                system_prompt = content
                continue

            if role == 'assistant':
                current_response = content
                thought, action = self._extract_thought_action(content)
                current_thought = thought if thought else content
                if action:
                    current_action = action

            elif role in ('user', 'tool') and current_action:
                if not content.startswith('<uploaded') and len(content) > 20:
                    turn = Turn(
                        turn_id=turn_id,
                        input=current_input,
                        response=current_response,
                        thought=current_thought,
                        action=current_action,
                        observation=content,
                    )
                    turn.action_type = self.classifier.classify(current_action)
                    turns.append(turn)
                    turn_id += 1
                    current_thought = ""
                    current_action = ""
                    current_response = ""
                current_input = content

            elif role == 'user':
                current_input = content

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
            turn.action_type = self.classifier.classify(current_action)
            turns.append(turn)

        prompt = data.get('prompt', data.get('issue', ''))
        # Fallback: extract from first user message in messages array
        if not prompt:
            for msg in messages:
                role = msg.get('role', '')
                content = msg.get('content', '')
                if isinstance(content, list):
                    content = ' '.join(c.get('text', str(c)) if isinstance(c, dict) else str(c) for c in content)
                if role == 'user' and content:
                    prompt = content
                    break
        return turns, {
            'format_type': 'moatless',
            'exit_status': '',
            'patch': '',
            'prompt': prompt,
            'system_prompt': system_prompt,
        }

    def _parse_chat_style(self, data: List) -> Tuple[List[Turn], Dict[str, Any]]:
        """Parse chat-style trajectory."""
        turns = []
        turn_id = 0
        current_thought = ""
        current_action = ""
        current_response = ""
        current_input = ""
        system_prompt = ""

        for msg in data:
            if not isinstance(msg, dict):
                continue

            role = msg.get('role', '')
            content = msg.get('content', '')

            if isinstance(content, list):
                content = ' '.join(c.get('text', str(c)) if isinstance(c, dict) else str(c) for c in content)

            if role == 'system' and not system_prompt:
                system_prompt = content
                continue

            if role == 'assistant':
                current_response = content
                thought, action = self._extract_thought_action(content)
                current_thought = thought if thought else content
                if action:
                    current_action = action

            elif role in ('user', 'tool') and current_action:
                if len(content) > 20:
                    turn = Turn(
                        turn_id=turn_id,
                        input=current_input,
                        response=current_response,
                        thought=current_thought,
                        action=current_action,
                        observation=content,
                    )
                    turn.action_type = self.classifier.classify(current_action)
                    turns.append(turn)
                    turn_id += 1
                    current_thought = ""
                    current_action = ""
                    current_response = ""
                current_input = content

            elif role == 'user':
                current_input = content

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
            turn.action_type = self.classifier.classify(current_action)
            turns.append(turn)

        return turns, {
            'format_type': 'joycode',
            'exit_status': '',
            'patch': '',
            'prompt': '',
            'system_prompt': system_prompt,
        }

    def parse_file(self, file_path: Path) -> Tuple[List[Turn], Dict[str, Any]]:
        """Parse - delegates to parse_directory."""
        if file_path.is_dir():
            return self.parse_directory(file_path)
        if file_path.suffix == '.json':
            try:
                with open(file_path, encoding='utf-8', errors='replace') as f:
                    data = json.load(f)
            except (json.JSONDecodeError, IOError):
                return [], {'format_type': self.format_type, 'prompt': '', 'system_prompt': ''}
            if isinstance(data, dict) and 'transitions' in data:
                return self._parse_agentic_loop_style(data)
        return [], {'format_type': self.format_type, 'prompt': '', 'system_prompt': ''}

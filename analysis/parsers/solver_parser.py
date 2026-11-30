"""
Parser for Solver agent format trajectories.

Handles: 20240920_solver, 20240924_solver, 20241028_solver

Format: .json files with event-based structure:
[{repo_name, id, event_type, event_data}, ...]
Event types include: solver_log, retrieval, editing, patch_generation, etc.
"""

import json
from pathlib import Path
from typing import List, Dict, Any, Tuple

from .base import BaseParser, Turn, ActionType


class SolverParser(BaseParser):
    """Parser for Solver agent trajectory format."""

    format_type = "solver"

    COMPATIBLE_MODELS = ['solver']

    # Event type to action mapping
    EVENT_ACTIONS = {
        'solver_log': 'log',
        'retrieval': 'search',
        'editing': 'edit file',
        'edit': 'edit file',
        'patch_generation': 'generate patch',
        'test_run': 'run test',
        'execution': 'run test',
        'code_analysis': 'analyze code',
        'file_read': 'view file',
        'create': 'create file',
        'submit': 'submit',
        'agent_thought': 'log',
    }

    def can_parse(self, file_path: Path, data: Any = None) -> bool:
        """Check if file is Solver format."""
        if file_path.suffix != '.json':
            return False

        if data is None:
            try:
                with open(file_path, encoding='utf-8', errors='replace') as f:
                    data = json.load(f)
            except (json.JSONDecodeError, IOError):
                return False

        # Solver is a list of events with event_type and event_data
        if not isinstance(data, list) or len(data) == 0:
            return False

        first_event = data[0]
        if not isinstance(first_event, dict):
            return False

        return 'event_type' in first_event and 'event_data' in first_event

    def parse_file(self, file_path: Path) -> Tuple[List[Turn], Dict[str, Any]]:
        """Parse Solver format trajectory file."""
        with open(file_path, encoding='utf-8', errors='replace') as f:
            data = json.load(f)

        turns = []
        turn_id = 0
        patch_text = ""
        exit_status = ""

        current_thought = ""
        current_action = ""
        pending_input = ""

        # Extract prompt and system_prompt from first events
        prompt_text = ''
        system_prompt = ''
        for event in data:
            if not isinstance(event, dict):
                continue
            event_type = event.get('event_type', '')
            event_data = event.get('event_data', {})
            event_patch = event.get('patch', '')
            if isinstance(event_data, dict):
                msg = event_data.get('message', '')
                cnt = event_data.get('content', '')
                if event_type in ('solver_log', 'agent_thought') and not prompt_text:
                    prompt_text = msg if msg else cnt
                    break
        pending_input = prompt_text

        for event in data:
            if not isinstance(event, dict):
                continue

            event_type = event.get('event_type', '')
            event_data = event.get('event_data', {})
            event_patch = event.get('patch', '')
            if event_patch:
                patch_text = str(event_patch)

            # Map event type to action
            action = self.EVENT_ACTIONS.get(event_type, event_type)

            # Build raw response from event for Turn.response
            raw_response = json.dumps(event_data) if isinstance(event_data, dict) else str(event_data)

            if event_patch and event_type in ('editing', 'edit', 'patch_generation', 'create') and not isinstance(event_data, dict):
                turn = Turn(
                    turn_id=turn_id,
                    input=pending_input,
                    response=raw_response,
                    thought=current_thought,
                    action=action,
                    observation=str(event_patch),
                )
                turn.action_type = self.classifier.classify(action)
                turns.append(turn)
                turn_id += 1
                current_thought = ""
                pending_input = str(event_patch) if event_patch else pending_input
                continue

            # Extract thought/observation from event_data
            if isinstance(event_data, dict):
                message = event_data.get('message', '')
                files = event_data.get('files', [])
                content = event_data.get('content', '')

                if event_type in ('solver_log', 'agent_thought'):
                    # This is typically a thought/plan
                    current_thought = message if message else content
                elif event_type == 'retrieval':
                    # File retrieval results
                    observation = self._format_retrieval(files)
                    if not observation:
                        observation = content if content else message
                    if current_thought or observation:
                        turn = Turn(
                            turn_id=turn_id,
                            input=pending_input,
                            response=raw_response,
                            thought=current_thought,
                            action=action,
                            observation=observation,
                        )
                        turn.action_type = self.classifier.classify(action)
                        turns.append(turn)
                        turn_id += 1
                        current_thought = ""
                        pending_input = observation if observation else pending_input
                elif event_type in ('editing', 'edit', 'patch_generation', 'create'):
                    # Code modification
                    observation = str(event_patch) if event_patch else (content if content else message)
                    if event_patch:
                        patch_text = str(event_patch)
                    turn = Turn(
                        turn_id=turn_id,
                        input=pending_input,
                        response=raw_response,
                        thought=current_thought if current_thought else message,
                        action=action,
                        observation=observation,
                    )
                    turn.action_type = self.classifier.classify(action)
                    turns.append(turn)
                    turn_id += 1
                    current_thought = ""
                    pending_input = observation if observation else pending_input
                elif event_type in ('execution', 'test_run'):
                    # Test/execution event
                    observation = content if content else message
                    turn = Turn(
                        turn_id=turn_id,
                        input=pending_input,
                        response=raw_response,
                        thought=current_thought if current_thought else message,
                        action=action,
                        observation=observation,
                    )
                    turn.action_type = self.classifier.classify(action)
                    turns.append(turn)
                    turn_id += 1
                    current_thought = ""
                    pending_input = observation if observation else pending_input
                elif event_type == 'submit':
                    # Submission event
                    observation = content if content else message
                    exit_status = 'submitted'
                    turn = Turn(
                        turn_id=turn_id,
                        input=pending_input,
                        response=raw_response,
                        thought=current_thought if current_thought else 'Submitting solution',
                        action=action,
                        observation=observation,
                    )
                    turn.action_type = self.classifier.classify(action)
                    turns.append(turn)
                    turn_id += 1
                    current_thought = ""
                    pending_input = observation if observation else pending_input
                else:
                    # Generic event - create turn if we have enough info
                    if message or content:
                        observation = content if content else message
                        if current_thought:
                            turn = Turn(
                                turn_id=turn_id,
                                input=pending_input,
                                response=raw_response,
                                thought=current_thought,
                                action=action,
                                observation=observation,
                            )
                            turn.action_type = self.classifier.classify(action)
                            turns.append(turn)
                            turn_id += 1
                            current_thought = ""
                            pending_input = observation if observation else pending_input
                        else:
                            current_thought = message if message else content

        return turns, {
            'format_type': self.format_type,
            'exit_status': exit_status,
            'patch': patch_text,
            'prompt': prompt_text,
            'system_prompt': system_prompt,
        }

    def _format_retrieval(self, files: List) -> str:
        """Format file retrieval results."""
        if not files:
            return ""

        lines = []
        for f in files[:10]:
            if isinstance(f, dict):
                path = f.get('path', '')
                score = f.get('score', '')
                relevance = f.get('relevance', '')
                lines.append(f"{path} (score: {score}) - {relevance[:50]}")
            else:
                lines.append(str(f))

        return '\n'.join(lines)

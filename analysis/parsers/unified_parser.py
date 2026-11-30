"""
Unified trajectory parser that auto-detects format and dispatches to appropriate parser.
"""

import json
import yaml
from pathlib import Path
from typing import List, Dict, Optional, Any, Tuple
import logging

from .base import BaseParser, Turn, Trajectory, ActionClassifier, ActionType
from .sweagent_parser import SWEAgentParser
from .openhands_parser import OpenHandsParser
from .frog_parser import FrogParser
from .chat_parser import ChatParser
from .skywork_parser import SkyworkParser
from .autocoderover_parser import AutoCodeRoverParser
from .lingma_parser import LingmaParser
from .agentless_parser import AgentlessParser
from .subdir_parser import SubdirParser
from .sweexp_parser import SWEExpParser
from .epam_parser import EPAMParser
from .gru_parser import GRUParser
from .devlo_parser import DevloParser
from .joycode_parser import JoyCodeParser
from .composio_parser import ComposioParser
from .multistage_parser import MultiStageParser
from .solver_parser import SolverParser
from .masai_parser import MASAIParser
from .blackbox_parser import BlackboxParser
from .prometheus_parser import PrometheusParser
from .tools_parser import ToolsParser
from .nfactorial_parser import NFactorialParser
from .nfactorial_v2_parser import NFactorialV2Parser
from .lingma_v2_parser import LingmaV2Parser
from .epam_v3_parser import EPAMv3Parser
from .epam_log_parser import EPAMLogParser
from .zai_parser import ZAIParser
from .learn_by_interact_parser import LearnByInteractParser
from .codestory_parser import CodeStoryParser
from .wandb_parser import WandBParser
from .agentscope_parser import AgentScopeParser
from .aime_parser import AIMEParser
from .amazon_nova_parser import AmazonNovaParser
from .artemis_parser import ArtemisParser
from .sonar_parser import SonarParser
from .nfactorial_dir_parser import NFactorialDirParser
from .composio_v2_parser import ComposioV2Parser
from .sweagent_subdir_parser import SWEAgentSubdirParser
from .agentless_lite_parser import AgentlessLiteParser
from .lingxi_traj_parser import LingxiTrajParser
from .swefixer_parser import SWEFixerParser
from .patchpilot_parser import PatchPilotParser
from .navie_parser import NavieParser
from .amazon_q_parser import AmazonQParser
from .warp_parser import WarpParser
from .deepswerl_parser import DeepSWERLParser
from .harness_ai_parser import HarnessAIParser
from .zencoder_parser import ZencoderParser
from .qodo_parser import QodoParser
from .augment_parser import AugmentParser
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class UnifiedParser:
    """
    Unified parser for all trajectory formats.

    Auto-detects the format and dispatches to the appropriate parser.
    """

    def __init__(self, base_path: str):
        """
        Initialize parser with base path to evaluation data.

        Args:
            base_path: Path to evaluation directory (e.g., experiments/evaluation)
        """
        self.base_path = Path(base_path)
        self.classifier = ActionClassifier()

        # Initialize all parsers (order matters - more specific first)
        self.parsers: List[BaseParser] = [
            SWEAgentParser(),
            EPAMParser(),      # Before chat (has llm_call_data)
            EPAMv3Parser(),    # .traj with attempt_N/author_name structure
            LingxiTrajParser(), # .traj text format with step markers
            GRUParser(),       # Has trajectory.details structure
            ComposioParser(),  # Langchain format with _traj.json
            ComposioV2Parser(), # Simple list format with _traj.json
            SolverParser(),    # Event-based format
            FrogParser(),
            SWEExpParser(),    # Before chat (has problem_statement)
            ZAIParser(),       # history list with action/message
            LearnByInteractParser(),  # List of strings with execute tags
            WandBParser(),     # solutionTrajectories structure
            AgentScopeParser(), # voting.json files
            AIMEParser(),      # tool/parameters/llm_call structure
            SonarParser(),     # List with role/blocks structure
            AmazonQParser(),   # Amazon Q boxed transcript .txt
            WarpParser(),      # Warp debug transcript .txt
            OpenHandsParser(),
            SkyworkParser(),
            SubdirParser(),    # Older flat moatless AgenticLoop .json
            ChatParser(),
        ]
        # Directory-based parsers (for subdirectory structures)
        self.dir_parsers: List[BaseParser] = [
            AutoCodeRoverParser(),
            LingmaParser(),
            LingmaV2Parser(),  # *_agent.json files
            JoyCodeParser(),   # Has completed_trajectory.json
            PatchPilotParser(), # repair_log/reproduce_logs structure (before multistage)
            SWEFixerParser(),  # edit_trajs.jsonl/retrieval_trajs.json
            MultiStageParser(), # Numbered JSON files (cortexa, patchpilot)
            NFactorialDirParser(), # sample_N.logs, locations.logs
            SWEAgentSubdirParser(), # .traj/.info.log in subdirs
            SubdirParser(),
        ]

        # Log file parsers
        self.log_parsers: List[BaseParser] = [
            HarnessAIParser(),  # [Iteration N/M] + Sending request .txt
            EPAMLogParser(),
            AgentlessParser(),
            AgentlessLiteParser(), # MCTS/refine patterns
            DevloParser(),     # Has Thought:/Response: blocks
            MASAIParser(),     # Has <reasoning>/<action> XML tags
            BlackboxParser(),  # Has TASK:/ACTION:/OBSERVATION: sections
            PrometheusParser(), # Has Executing command:/Command output:
            ToolsParser(),     # Has colored THOUGHT:/ACTION:/OBSERVATION:
            CodeStoryParser(), # MCTS tree + Action/Observation sections
            ArtemisParser(),   # JSON messages with toolCalls
            AmazonNovaParser(), # JSON lines with XML action tags
            DeepSWERLParser(),  # Step N / <function=X> / Observation
            ZencoderParser(),  # ╭─[N][AI/TOOL] boxed messages
            QodoParser(),      # Used tool: X / ✓ Success
            AugmentParser(),   # ANSI calling tool 'X' with input
            NFactorialV2Parser(), # Has bash scripts + Exit code (before v1)
            NFactorialParser(), # Has <file>/<search>/<replace> blocks
        ]

        # JSONL file parsers
        self.jsonl_parsers: List[BaseParser] = [
            NavieParser(),     # {type, message: {role, content}} JSONL
        ]

    def detect_format(self, file_path: Path) -> Optional[BaseParser]:
        """
        Detect the format of a trajectory file or directory.

        Returns:
            The appropriate parser, or None if no parser can handle it
        """
        # Check directory-based parsers first
        if file_path.is_dir():
            for parser in self.dir_parsers:
                if parser.can_parse(file_path):
                    return parser
            return None

        # Check log file parsers
        if file_path.suffix == '.log':
            # Fast-reject infrastructure/server logs that contain no agent data
            # UNLESS they have EPAM or other known agent markers
            try:
                with open(file_path, 'r', encoding='utf-8', errors='replace') as f:
                    head = f.read(2000)
                if head.startswith(('INFO:', '[0mINFO:')) and 'HTTP/1.1"' in head:
                    # Potential server log, check for agent markers before rejecting
                    if not any(marker in head for marker in ('Entering new AgentExecutor chain', 'Timestamp:', 'Level: INFO | UUID:')):
                        return None  # Server request logs, not agent trajectory
            except IOError:
                pass

            for parser in self.log_parsers:
                if parser.can_parse(file_path):
                    return parser
            return None

        # Check .txt files (tools_claude invoke format, agentscope trails)
        if file_path.suffix == '.txt':
            # Try log parsers first (tools_claude .txt, artemis, etc.)
            for parser in self.log_parsers:
                if parser.can_parse(file_path):
                    return parser
            # Then try general parsers (agentscope)
            for parser in self.parsers:
                if parser.can_parse(file_path):
                    return parser
            return None

        # Check .jsonl files (SWE-Fixer, Navie)
        if file_path.suffix == '.jsonl':
            for parser in self.dir_parsers:
                if parser.can_parse(file_path):
                    return parser
            for parser in self.jsonl_parsers:
                if parser.can_parse(file_path):
                    return parser
            return None

        # Try to load JSON data once
        data = None
        json_failed = False
        if file_path.suffix in ('.json', '.traj'):
            try:
                with open(file_path, encoding='utf-8', errors='replace') as f:
                    data = json.load(f)
            except (json.JSONDecodeError, IOError):
                json_failed = True

        # Try each file-based parser
        for parser in self.parsers:
            if parser.can_parse(file_path, data):
                return parser

        # For .traj files that aren't JSON, try text-based parsers
        if json_failed and file_path.suffix == '.traj':
            # Try LingxiTrajParser for text-based .traj files
            for parser in self.parsers:
                if hasattr(parser, 'format_type') and parser.format_type == 'lingxi_traj':
                    if parser.can_parse(file_path):
                        return parser

        return None

    def parse_file(self, file_path: Path) -> Tuple[List[Turn], Dict[str, Any]]:
        """
        Parse a trajectory file.

        Returns:
            Tuple of (list of turns, info dict)
        """
        parser = self.detect_format(file_path)
        if parser:
            turns, info = parser.parse_file(file_path)
            return self._normalize_turns(turns), info
        else:
            logger.debug(f"No parser found for {file_path}")
            return [], {'format_type': 'unknown'}

    def _normalize_turns(self, turns: List[Turn]) -> List[Turn]:
        """Normalize parser output to the SCHEMA.md turn contract."""
        normalized: List[Turn] = []
        for idx, turn in enumerate(turns or []):
            if not isinstance(turn, Turn):
                continue
            turn.turn_id = idx
            for attr in ('input', 'response', 'thought', 'action', 'observation', 'agent_phase'):
                value = getattr(turn, attr, "")
                if value is None:
                    value = ""
                elif not isinstance(value, str):
                    value = str(value)
                setattr(turn, attr, value)
            if not isinstance(turn.execution_time, (int, float)):
                turn.execution_time = 0.0
            else:
                turn.execution_time = float(turn.execution_time)
            if not isinstance(turn.action_type, ActionType):
                turn.action_type = self.classifier.classify(turn.action) if turn.action else self.classifier.classify("")
            normalized.append(turn)
        return normalized

    def parse_model(self, subset: str, model_name: str) -> List[Trajectory]:
        """
        Parse all trajectories for a model.

        Args:
            subset: e.g., 'bash-only', 'verified'
            model_name: e.g., '20240402_sweagent_claude3opus'

        Returns:
            List of Trajectory objects
        """
        model_path = self.base_path / subset / model_name
        trajs_path = model_path / 'trajs'
        logs_path = model_path / 'logs'

        if not trajs_path.exists():
            logger.warning(f"Trajs directory not found: {trajs_path}")
            return []

        # Load resolution status
        instance_results = self._load_instance_results(model_path)

        trajectories = []

        # Check directory structure
        items = list(trajs_path.iterdir())
        if not items:
            return []

        # Check for nested vs flat structure robustly (not just first item)
        # Exclude known non-trajectory files (infrastructure logs, metadata)
        EXCLUDED_FILENAMES = {'preds.json', '.DS_Store', 'minisweagent.log'}
        has_dirs = any(item.is_dir() for item in items)
        has_traj_files = any(
            item.is_file() and item.suffix in ('.traj', '.json', '.log', '.txt', '.jsonl')
            and item.name not in EXCLUDED_FILENAMES
            and not item.name.startswith('exit_statuses')
            for item in items
        )
        is_nested = has_dirs and not has_traj_files

        if is_nested:
            # Nested structure: trajs/<instance_id>/<file> or trajs/<instance_id>/
            for task_dir in trajs_path.iterdir():
                if not task_dir.is_dir():
                    continue

                instance_id = task_dir.name

                # Try directory-based parsers first (AutoCodeRover, Lingma, etc.)
                dir_parser = None
                for parser in self.dir_parsers:
                    if parser.can_parse(task_dir):
                        dir_parser = parser
                        break

                if dir_parser:
                    traj = self._parse_single_dir(
                        task_dir, instance_id, model_name, subset,
                        instance_results, logs_path, dir_parser
                    )
                else:
                    # Try to find a trajectory file
                    traj_file = self._find_trajectory_file(task_dir)
                    if traj_file:
                        traj = self._parse_single(
                            traj_file, instance_id, model_name, subset,
                            instance_results, logs_path
                        )
                    else:
                        traj = None

                if traj:
                    trajectories.append(traj)
        else:
            # Flat structure: trajs/<instance_id>.<ext>
            for traj_file in trajs_path.iterdir():
                if not traj_file.is_file():
                    continue
                if traj_file.suffix not in ('.traj', '.json', '.log', '.txt', '.jsonl'):
                    continue

                instance_id = traj_file.stem
                if instance_id.endswith('.traj'):
                    instance_id = instance_id[:-5]

                traj = self._parse_single(
                    traj_file, instance_id, model_name, subset,
                    instance_results, logs_path
                )
                if isinstance(traj, list):
                    trajectories.extend(traj)
                elif traj:
                    trajectories.append(traj)

        return trajectories

    def _find_trajectory_file(self, task_dir: Path) -> Optional[Path]:
        """Find the trajectory file in a task directory (deterministic order)."""
        # Prefer .traj > .traj.json > .json, sorted for determinism
        candidates = sorted(task_dir.iterdir(), key=lambda f: f.name)
        for suffix_check in ['.traj', '.traj.json', '.json']:
            for f in candidates:
                if suffix_check == '.traj.json':
                    if f.name.endswith('.traj.json'):
                        return f
                elif f.suffix == suffix_check:
                    return f
        return None

    def _load_instance_results(self, model_path: Path) -> Dict:
        """Load instance resolution results."""
        instance_results = {}

        # Try per_instance_details.json first
        pid_path = model_path / 'per_instance_details.json'
        if pid_path.exists():
            try:
                with open(pid_path, encoding='utf-8', errors='replace') as f:
                    instance_results = json.load(f)
            except (json.JSONDecodeError, IOError) as e:
                logger.warning(f"Error loading {pid_path}: {e}")

        # Try results/results.json as fallback
        if not instance_results:
            results_path = model_path / 'results' / 'results.json'
            if results_path.exists():
                try:
                    with open(results_path, encoding='utf-8', errors='replace') as f:
                        results_data = json.load(f)

                    # SWE-bench format: {"resolved": [id1, id2, ...], "no_generation": [...], ...}
                    if 'resolved' in results_data and isinstance(results_data['resolved'], list):
                        for inst_id in results_data['resolved']:
                            instance_results[inst_id] = {'resolved': True}
                    else:
                        # Legacy format: {"instance_id": {"resolved": bool}, ...}
                        for inst_id, result in results_data.items():
                            if isinstance(result, dict):
                                instance_results[inst_id] = {'resolved': result.get('resolved', False)}
                except (json.JSONDecodeError, IOError, TypeError) as e:
                    logger.warning(f"Error loading {results_path}: {e}")

        return instance_results

    def _get_resolved_status(self, instance_id: str, instance_results: Dict, logs_path: Path) -> bool:
        """Get resolution status for an instance."""
        # Check per_instance_details
        if instance_id in instance_results:
            return instance_results[instance_id].get('resolved', False)

        # Check logs/<instance_id>/report.json
        if logs_path.exists():
            report_path = logs_path / instance_id / 'report.json'
            if report_path.exists():
                try:
                    with open(report_path, encoding='utf-8', errors='replace') as f:
                        report_data = json.load(f)
                    if instance_id in report_data:
                        return report_data[instance_id].get('resolved', False)
                except (json.JSONDecodeError, IOError, TypeError) as e:
                    logger.warning(f"Error loading {report_path}: {e}")

        return False

    def _parse_single_dir(
        self, dir_path: Path, instance_id: str, model_name: str, subset: str,
        instance_results: Dict, logs_path: Path, parser: BaseParser
    ) -> Optional[Trajectory]:
        """Parse a directory-based trajectory."""
        try:
            turns, info = parser.parse_directory(dir_path)
            turns = self._normalize_turns(turns)
            resolved = self._get_resolved_status(instance_id, instance_results, logs_path)
            instance_info = instance_results.get(instance_id, {})

            return Trajectory(
                instance_id=instance_id,
                model_name=model_name,
                subset=subset,
                prompt=info.get('prompt', ''),
                system_prompt=info.get('system_prompt', ''),
                resolved=resolved,
                turns=turns,
                patch=info.get('patch', ''),
                exit_status=info.get('exit_status', ''),
                cost=info.get('cost', instance_info.get('cost', 0.0)),
                api_calls=info.get('api_calls', instance_info.get('api_calls', 0)),
                format_type=info.get('format_type', parser.format_type),
            )
        except Exception as e:
            logger.error(f"Error parsing {dir_path}: {e}")
            return None

    def _parse_single(
        self, traj_file: Path, instance_id: str, model_name: str, subset: str,
        instance_results: Dict, logs_path: Path
    ) -> Optional[Trajectory]:
        """Parse a single trajectory file."""
        try:
            turns, info = self.parse_file(traj_file)

            # Some parsers store many instances in one file (e.g. verified_trajs.jsonl).
            if info.get('instances'):
                trajectories = []
                for instance in info['instances']:
                    inst_id = instance.get('instance_id', instance_id)
                    resolved = self._get_resolved_status(inst_id, instance_results, logs_path)
                    instance_info = instance_results.get(inst_id, {})
                    trajectories.append(Trajectory(
                        instance_id=inst_id,
                        model_name=model_name,
                        subset=subset,
                        prompt=instance.get('prompt', ''),
                        system_prompt=instance.get('system_prompt', ''),
                        resolved=resolved,
                        turns=instance.get('turns', []),
                        patch=instance.get('patch', ''),
                        exit_status=instance.get('exit_status', ''),
                        cost=instance.get('cost', instance_info.get('cost', 0.0)),
                        api_calls=instance.get('api_calls', instance_info.get('api_calls', 0)),
                        format_type=info.get('format_type', 'unknown'),
                    ))
                return trajectories

            resolved = self._get_resolved_status(instance_id, instance_results, logs_path)
            instance_info = instance_results.get(instance_id, {})

            return Trajectory(
                instance_id=instance_id,
                model_name=model_name,
                subset=subset,
                prompt=info.get('prompt', ''),
                system_prompt=info.get('system_prompt', ''),
                resolved=resolved,
                turns=turns,
                patch=info.get('patch', ''),
                exit_status=info.get('exit_status', ''),
                cost=info.get('cost', instance_info.get('cost', 0.0)),
                api_calls=info.get('api_calls', instance_info.get('api_calls', 0)),
                format_type=info.get('format_type', 'unknown'),
            )

        except Exception as e:
            logger.error(f"Error parsing {traj_file}: {e}")
            return None

    def get_model_metadata(self, subset: str, model_name: str) -> Dict:
        """Get model metadata from metadata.yaml."""
        metadata_path = self.base_path / subset / model_name / 'metadata.yaml'
        if not metadata_path.exists():
            return {}
        try:
            with open(metadata_path, encoding='utf-8', errors='replace') as f:
                return yaml.safe_load(f) or {}
        except (yaml.YAMLError, IOError) as e:
            logger.warning(f"Error loading metadata for {model_name}: {e}")
            return {}


def print_trajectory_summary(traj: Trajectory):
    """Print a summary of a trajectory."""
    print(f"\n{'='*60}")
    print(f"Instance: {traj.instance_id}")
    print(f"Model: {traj.model_name}")
    print(f"Format: {traj.format_type}")
    print(f"Resolved: {traj.resolved}")
    print(f"Turns: {traj.num_turns}")
    print(f"Exploration Ratio: {traj.exploration_ratio:.2%}")

    # Action type distribution
    from collections import Counter
    action_counts = Counter(turn.action_type.value for turn in traj.turns)
    print(f"Action Distribution: {dict(action_counts)}")

    # Print first few turns
    if traj.turns:
        print(f"\nFirst 3 turns:")
        for turn in traj.turns[:3]:
            print(f"\n  Turn {turn.turn_id} ({turn.action_type.value}):")
            print(f"    Action: {turn.action[:80]}..." if len(turn.action) > 80 else f"    Action: {turn.action}")


if __name__ == "__main__":
    import argparse

    arg_parser = argparse.ArgumentParser(description="Parse SWE-bench trajectories")
    arg_parser.add_argument("--base-path", default="experiments/evaluation", help="Path to evaluation directory")
    arg_parser.add_argument("--subset", default="verified", help="Subset to parse")
    arg_parser.add_argument("--model", default=None, help="Specific model to parse")
    arg_parser.add_argument("--limit", type=int, default=5, help="Limit trajectories to show")

    args = arg_parser.parse_args()

    parser = UnifiedParser(args.base_path)

    if args.model:
        trajectories = parser.parse_model(args.subset, args.model)
        print(f"\nParsed {len(trajectories)} trajectories from {args.model}")

        for traj in trajectories[:args.limit]:
            print_trajectory_summary(traj)
    else:
        # Parse all models in subset
        subset_path = parser.base_path / args.subset
        model_dirs = [d.name for d in subset_path.iterdir() if d.is_dir()]

        total = 0
        for model_name in sorted(model_dirs)[:10]:  # Limit to first 10 models
            trajectories = parser.parse_model(args.subset, model_name)
            if trajectories:
                total += len(trajectories)
                print(f"{model_name}: {len(trajectories)} trajectories")

        print(f"\nTotal: {total} trajectories")

#!/usr/bin/env python3
"""Shared dataset loading, taxonomy, feature extraction, and statistics for the 3-RQ study."""

from __future__ import annotations

import csv
import json
import math
import re
import warnings
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats
from scipy.cluster import hierarchy, vq
from scipy.spatial import distance


ACTION_TYPES = ("exploration", "modification", "test", "navigation", "utility", "unknown")
MIN_ARCH_TRAJECTORIES = 100
MAX_UNKNOWN_RATE_FOR_ACTION_ANALYSIS = 0.50
DEFAULT_UNKNOWN_RATE_THRESHOLD = 0.20
RQ2_BONFERRONI_ALPHA = 0.05 / 35.0
RQ3_CASCADE_ALPHA = 0.05 / 4.0
BOOTSTRAP_ITERATIONS = 80
DECILES = 10

ERROR_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in (
        r"traceback",
        r"syntaxerror",
        r"importerror",
        r"valueerror",
        r"typeerror",
        r"attributeerror",
        r"nameerror",
        r"keyerror",
        r"indexerror",
        r"assertionerror",
        r"permission denied",
        r"timed out|timeout",
        r"command not found|returned non-zero exit status|exit code",
        r"no such file or directory|file not found|oserror|ioerror",
        r"failed|failure|error:",
    )
]

LLM_SERIES_RULES: Sequence[Tuple[str, str]] = (
    (r"claude[-_ ]?opus[-_ ]?4[-_ ]?5|opus[-_ ]?4[-_ ]?5", "claude-4.5-opus"),
    (r"claude[-_ ]?(?:sonnet[-_ ]?)?4[-_ ]?5(?:[-_ ]?sonnet)?|sonnet[-_ ]?4[-_ ]?5", "claude-4.5-sonnet"),
    (r"claude[-_ ]?4[-_ ]?opus|claude[-_ ]?opus[-_ ]?4|opus[-_ ]?4", "claude-4-opus"),
    (r"claude[-_ ]?3[-_ ]?5[-_ ]?haiku|claude[-_ ]?3[.]?5[-_ ]?haiku|haiku[-_ ]?20241022", "claude-3.5-haiku"),
    (r"claude[-_ ]?3[-_ ]?7[-_ ]?sonnet|claude[-_ ]?3[.]?7[-_ ]?sonnet", "claude-3.7-sonnet"),
    (
        r"claude[-_ ]?4[-_ ]?sonnet|claude[-_ ]?sonnet[-_ ]?4(?![-_ ]?5)|claude_4_sonnet|sonnet[-_ ]?4[-_ ]?20250514",
        "claude-4-sonnet",
    ),
    (
        r"claude[-_ ]?3[-_ ]?5[-_ ]?sonnet|claude[-_ ]?3[.]?5[-_ ]?sonnet|claude3[.]?5sonnet|claude3[.]?5|sonnet[-_ ]?20241022",
        "claude-3.5-sonnet",
    ),
    (r"claude3opus|claude[-_ ]?3[-_ ]?opus", "claude-3-opus"),
    (r"gpt-4o|gpt4o", "gpt-4o"),
    (r"gpt[-_ ]?4[.]?1", "gpt-4.1"),
    (r"gpt[-_ ]?5[.]?2", "gpt-5.2"),
    (r"gpt[-_ ]?5[.]?1", "gpt-5.1"),
    (r"gpt-5", "gpt-5"),
    (r"gpt-oss", "gpt-oss"),
    (r"o4-mini", "o4-mini"),
    (r"\bo3\b|o3[-_]", "o3"),
)

LLM_FAMILY_RULES: Sequence[Tuple[str, str]] = (
    (r"gpt-4o|gpt4o", "gpt-4o"),
    (r"gpt[-_ ]?4[.]?1", "gpt-4.1"),
    (r"gpt-5", "gpt-5"),
    (r"gpt-oss", "gpt-oss"),
    (r"o4-mini", "o4-mini"),
    (r"(?:^|[_-])o3(?:$|[_-])", "o3"),
    (r"gemini", "gemini"),
    (r"qwen", "qwen"),
    (r"llama", "llama"),
    (r"deepseek", "deepseek"),
    (r"kimi", "kimi"),
    (r"glm", "glm"),
    (r"minimax", "minimax"),
    (r"devstral", "devstral"),
    (r"claude|sonnet|opus|haiku", "claude"),
)

FRAMEWORK_RULES: Sequence[Tuple[str, str]] = (
    (r"mini-v|mini[-_]?swe", "mini-swe-agent"),
    (r"sweagent|codesweep|emergent", "SWE-Agent"),
    (r"openhands", "OpenHands"),
    (r"trae", "Trae"),
    (r"refact", "Refact Agent"),
    (r"bloop", "Bloop"),
    (r"marscode", "MarsCode"),
    (r"enginelabs", "EngineLabs"),
    (r"codeshellagent", "CodeShellAgent"),
    (r"skywork|sage_openhands", "Skywork/OpenHands"),
    (r"salesforceairesearch_sage|sage_bash", "SAGE"),
    (r"agentless", "Agentless"),
    (r"autocoderover", "AutoCodeRover"),
    (r"swe-fixer|swefixer", "SWE-Fixer"),
    (r"moatless", "Moatless"),
    (r"masai", "MASAI"),
    (r"epam", "EPAM"),
    (r"composio", "Composio"),
    (r"devlo", "Devlo"),
    (r"codestory", "CodeStory"),
    (r"solver", "Solver"),
    (r"nfactorial", "NFactorial"),
    (r"artemis", "Artemis"),
    (r"amazon-q", "Amazon Q"),
    (r"amazon\.nova", "Amazon Nova"),
    (r"prometheus", "Prometheus"),
    (r"zai", "ZAI"),
    (r"lingma", "Lingma"),
    (r"lingxi", "Lingxi"),
    (r"sonar", "Sonar"),
    (r"frog", "Frog"),
    (r"wandb", "WandB Programmer"),
    (r"patchpilot", "PatchPilot"),
    (r"cortexa", "Cortexa"),
    (r"warp", "Warp"),
    (r"joycode", "JoyCode"),
    (r"navie", "Navie"),
    (r"learn_by_interact", "Learn-by-Interact"),
    (r"aime", "AIME"),
    (r"(?:^|\D)tools_", "Tools"),
)

# ---------------------------------------------------------------------------
# Interaction Protocol Taxonomy
#
# The paper uses the term "interaction protocol type" for the 5-category grouping
# of agent models based on data-driven clustering of observable trajectory
# trace properties: compact_retrieval, compact_routine, moderate_exploratory,
# extended_exploratory, extended_directive.
#
# Classification is determined by k-means clustering (k=5) on three features
# computed from parsed trajectories: log1p(median_turns), avg_transition_entropy,
# avg_exploration_front_loading. See taxonomy_from_traces.py for details.
#
# The mapping is loaded from results/taxonomy_mapping.csv at runtime.
# Code-level variable and column names (e.g. `architecture`, `infer_architecture`)
# are kept as-is for backward compatibility with existing CSV outputs.
# ---------------------------------------------------------------------------

# Data-driven taxonomy mapping: loaded from CSV at module level
_TAXONOMY_MAPPING: Dict[str, str] = {}  # key: "subset/model_directory" -> protocol_type

def _load_taxonomy_mapping() -> None:
    """Load data-driven taxonomy from taxonomy_mapping.csv."""
    global _TAXONOMY_MAPPING
    if _TAXONOMY_MAPPING:
        return
    # An explicit taxonomy file or directory takes precedence over the default locations.
    import os as _os
    candidates = []
    _env = _os.environ.get("EF_TAXONOMY")
    if _env:
        _p = Path(_env)
        candidates.append(_p if _p.suffix == ".csv" else _p / "taxonomy_mapping.csv")
    candidates += [
        Path(__file__).resolve().parents[1] / "results" / "taxonomy_mapping.csv",
        Path(__file__).resolve().parents[2] / "results" / "taxonomy_mapping.csv",
    ]
    for path in candidates:
        if path.exists():
            import csv as _csv
            with open(path) as f:
                for row in _csv.DictReader(f):
                    key = f"{row['subset']}/{row['model_directory']}"
                    _TAXONOMY_MAPPING[key] = row.get("protocol_type", "unknown")
            break

# Legacy format-type sets (kept for reference only, not used in classification)
TOOL_SINGLE_LOOP_FORMATS = {
    "sweagent", "sweagent_subdir", "openhands", "tools", "skywork",
    "amazon_q", "amazon_nova", "artemis", "sonar", "chat", "wandb", "warp",
    "gru", "aime", "codestory", "composio", "frog", "joycode", "moatless",
    "prometheus", "zai", "agentscope",
}
MULTI_PHASE_FORMATS = {"masai", "epam", "epam_log", "epam_v3", "multistage", "solver"}
RETRIEVAL_FIRST_FORMATS = {
    "agentless", "agentless_lite", "autocoderover", "swefixer",
    "lingma", "lingma_v2", "sweexp",
}


@dataclass
class ModelRecord:
    subset: str
    model_name: str
    model_name_normalized: str
    framework: str
    architecture: str
    llm_family: str
    llm_series: str
    format_type: str
    total_trajectories: int
    total_turns: int
    resolved_count: int
    resolution_rate: float
    unknown_rate: float
    zero_turn_trajectories: int
    mean_turns: float
    exploration_ratio: float
    modification_ratio: float
    test_ratio: float
    navigation_ratio: float
    utility_ratio: float
    first_modification_timing: float
    first_test_timing: float
    transition_point: float
    error_rate: float
    cascade_rate: float
    recovery_rate: float
    test_frequency: float
    repetition_rate: float
    efficiency_ratio: float
    late_stage_entropy: float
    mean_cascade_length: float
    metadata_only_rate: float
    valid_for_action_analysis: bool


@dataclass
class ModelMetadata:
    framework: str
    llm_family: str
    llm_series: str
    model_name_normalized: str
    format_type: str


@dataclass
class TrajectoryMetrics:
    resolved: bool
    turns: int
    action_counts: Counter
    first_modification_timing: float
    first_test_timing: float
    transition_point: float
    error_rate: float
    cascade_lengths: List[int]
    recovery: bool
    repetition_rate: float
    test_frequency: float
    efficiency_ratio: float
    late_stage_entropy: float
    unknown_turn_ratio: float


def cache_subset_name(subset: Optional[str]) -> str:
    return subset if subset else "both"


def iter_parsed_model_dirs(parsed_dir: Path, subset: Optional[str] = None) -> Iterable[Tuple[str, Path]]:
    subsets = [subset] if subset else sorted(p.name for p in parsed_dir.iterdir() if p.is_dir())
    for subset_name in subsets:
        subset_dir = parsed_dir / subset_name
        if not subset_dir.is_dir():
            continue
        for model_dir in sorted(p for p in subset_dir.iterdir() if p.is_dir()):
            yield subset_name, model_dir


def infer_llm_family(model_name: str) -> str:
    lowered = model_name.lower()
    for pattern, family in LLM_FAMILY_RULES:
        if re.search(pattern, lowered):
            return family
    return "other"


def infer_llm_series(model_name: str) -> str:
    lowered = model_name.lower()
    for pattern, series in LLM_SERIES_RULES:
        if re.search(pattern, lowered):
            return series
    family = infer_llm_family(model_name)
    return family if family != "other" else "other"


def infer_framework(model_name: str, format_type: str, subset: str) -> str:
    lowered = model_name.lower()
    if subset == "bash-only":
        return "mini-swe-agent"
    for pattern, framework in FRAMEWORK_RULES:
        if re.search(pattern, lowered):
            return framework
    if format_type == "tools":
        return "Tools"
    if format_type == "chat":
        return "Chat Agent"
    if format_type == "unknown":
        return "Unknown"
    return format_type


def infer_architecture(subset: str, framework: str, format_type: str,
                       model_directory: str = "") -> str:
    """Infer interaction protocol type from data-driven taxonomy mapping.

    Uses k-means clustering on trace properties (median_turns, transition_entropy,
    exploration_front_loading) to classify models into 5 types:
      compact_retrieval, compact_routine, moderate_exploratory,
      extended_exploratory, extended_directive.

    Falls back to legacy rule-based classification if mapping is unavailable.
    """
    _load_taxonomy_mapping()

    # Try data-driven mapping first
    if model_directory:
        key = f"{subset}/{model_directory}"
        if key in _TAXONOMY_MAPPING:
            return _TAXONOMY_MAPPING[key]

    # Fallback: legacy rule-based (for backward compatibility)
    if subset == "bash-only":
        return "moderate_exploratory"  # mini-swe-agent default
    if format_type in RETRIEVAL_FIRST_FORMATS:
        return "compact_retrieval"
    if format_type in MULTI_PHASE_FORMATS:
        return "compact_retrieval"  # most multi_phase are compact
    if format_type in TOOL_SINGLE_LOOP_FORMATS:
        return "extended_exploratory"
    return "moderate_exploratory"


def is_error_observation(text: str) -> bool:
    if not text:
        return False
    lowered = text.lower()
    return any(pattern.search(lowered) for pattern in ERROR_PATTERNS)


def shannon_entropy(labels: Sequence[str]) -> float:
    if not labels:
        return 0.0
    counts = Counter(labels)
    total = float(len(labels))
    entropy = 0.0
    for count in counts.values():
        p = count / total
        entropy -= p * math.log2(p)
    return entropy


def safe_mean(values: Sequence[float], default: float = 0.0) -> float:
    return float(np.mean(values)) if values else default


def safe_median(values: Sequence[float], default: float = 0.0) -> float:
    return float(np.median(values)) if values else default


def safe_percentile_interval(values: Sequence[float], low: float = 2.5, high: float = 97.5) -> Tuple[float, float]:
    if not values:
        return 0.0, 0.0
    arr = np.array(values, dtype=float)
    return float(np.percentile(arr, low)), float(np.percentile(arr, high))


def load_trajectory_file(path: Path) -> Dict[str, Any]:
    with open(path, encoding="utf-8", errors="replace") as handle:
        return json.load(handle)


def classify_turn_action(turn: Dict[str, Any]) -> str:
    action_type = str(turn.get("action_type", "") or "").strip().lower()
    if action_type in ACTION_TYPES:
        return action_type
    return "unknown"


def normalize_turns(traj: Dict[str, Any]) -> List[Dict[str, Any]]:
    return list(traj.get("turns", []) or [])


def error_flags(turns: Sequence[Dict[str, Any]]) -> List[bool]:
    return [is_error_observation(str(turn.get("observation", "") or "")) for turn in turns]


def decile_index(idx: int, n_turns: int) -> int:
    if n_turns <= 1:
        return 0
    return min(DECILES - 1, int(math.floor((idx / n_turns) * DECILES)))


def first_error_index(turns: Sequence[Dict[str, Any]]) -> Optional[int]:
    for idx, turn in enumerate(turns):
        if is_error_observation(str(turn.get("observation", "") or "")):
            return idx
    return None


def first_non_error_after(turns: Sequence[Dict[str, Any]], start_idx: int) -> Optional[int]:
    for idx in range(start_idx + 1, len(turns)):
        if not is_error_observation(str(turns[idx].get("observation", "") or "")):
            return idx
    return None


def post_error_next_actions(turns: Sequence[Dict[str, Any]]) -> Counter:
    counts: Counter = Counter()
    for idx, turn in enumerate(turns[:-1]):
        if is_error_observation(str(turn.get("observation", "") or "")):
            counts[classify_turn_action(turns[idx + 1])] += 1
    return counts


def trajectory_action_deciles(turns: Sequence[Dict[str, Any]]) -> List[Counter]:
    bins = [Counter() for _ in range(DECILES)]
    if not turns:
        return bins
    for idx, turn in enumerate(turns):
        bins[decile_index(idx, len(turns))][classify_turn_action(turn)] += 1
    return bins


def identifiable_phase(turn: Dict[str, Any]) -> Optional[str]:
    phase = str(turn.get("agent_phase", "") or "").strip().lower()
    if phase and phase not in {"unknown", "none", "nan"}:
        return phase
    return None


def phase_rows_for_trajectory(traj: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    turns = normalize_turns(traj)
    if not turns:
        return rows
    phase_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    transition_points: Dict[str, int] = {}
    for idx, turn in enumerate(turns):
        phase = identifiable_phase(turn)
        if not phase:
            continue
        phase_groups[phase].append(turn)
        transition_points.setdefault(phase, idx)
    for phase, phase_turns in sorted(phase_groups.items(), key=lambda item: transition_points[item[0]]):
        rows.append(
            {
                "phase": phase,
                "turns": len(phase_turns),
                "transition_timing": (transition_points[phase] + 1) / len(turns),
                "error_rate": safe_mean([1.0 if is_error_observation(str(t.get("observation", "") or "")) else 0.0 for t in phase_turns]),
                "resolution": bool(traj.get("resolved", False)),
                "exploration_ratio": safe_mean([1.0 if classify_turn_action(t) == "exploration" else 0.0 for t in phase_turns]),
                "modification_ratio": safe_mean([1.0 if classify_turn_action(t) == "modification" else 0.0 for t in phase_turns]),
                "test_ratio": safe_mean([1.0 if classify_turn_action(t) == "test" else 0.0 for t in phase_turns]),
            }
        )
    return rows


def compute_trajectory_metrics(traj: Dict[str, Any]) -> TrajectoryMetrics:
    turns = normalize_turns(traj)
    n_turns = len(turns)
    action_counts: Counter = Counter()
    action_sequence: List[str] = []
    errors = error_flags(turns)

    first_modification_idx: Optional[int] = None
    first_test_idx: Optional[int] = None
    transition_idx: Optional[int] = None
    exploration_so_far = 0
    modification_so_far = 0
    repeated = 0

    previous_action = None
    for idx, turn in enumerate(turns):
        action_type = classify_turn_action(turn)
        action_counts[action_type] += 1
        action_sequence.append(action_type)

        if action_type == "exploration":
            exploration_so_far += 1
        elif action_type == "modification":
            modification_so_far += 1
            if first_modification_idx is None:
                first_modification_idx = idx
        elif action_type == "test" and first_test_idx is None:
            first_test_idx = idx

        if transition_idx is None and modification_so_far > exploration_so_far:
            transition_idx = idx

        action_text = str(turn.get("action", "") or "")
        if previous_action is not None and action_text and action_text == previous_action:
            repeated += 1
        previous_action = action_text if action_text else previous_action

    cascades: List[int] = []
    current = 0
    for err in errors:
        if err:
            current += 1
        elif current:
            cascades.append(current)
            current = 0
    if current:
        cascades.append(current)

    first_error = first_error_index(turns)
    recovery = False
    if first_error is not None:
        recovered_idx = first_non_error_after(turns, first_error)
        recovery = recovered_idx is not None and (recovered_idx - first_error) <= 2

    last_thirty = action_sequence[max(0, math.floor(0.7 * n_turns)) :]

    return TrajectoryMetrics(
        resolved=bool(traj.get("resolved", False)),
        turns=n_turns,
        action_counts=action_counts,
        first_modification_timing=((first_modification_idx + 1) / n_turns) if first_modification_idx is not None and n_turns else 1.0,
        first_test_timing=((first_test_idx + 1) / n_turns) if first_test_idx is not None and n_turns else 1.0,
        transition_point=((transition_idx + 1) / n_turns) if transition_idx is not None and n_turns else 1.0,
        error_rate=(sum(errors) / n_turns) if n_turns else 0.0,
        cascade_lengths=cascades,
        recovery=recovery,
        repetition_rate=(repeated / max(n_turns - 1, 1)) if n_turns > 1 else 0.0,
        test_frequency=(action_counts["test"] / n_turns) if n_turns else 0.0,
        efficiency_ratio=((n_turns - (sum(errors) + repeated)) / n_turns) if n_turns else 0.0,
        late_stage_entropy=shannon_entropy(last_thirty),
        unknown_turn_ratio=(action_counts["unknown"] / n_turns) if n_turns else 0.0,
    )


def validate_model_metadata(subset: str, model_dir: Path, metadata: Optional[ModelMetadata]) -> ModelMetadata:
    if metadata is None:
        raise ValueError(
            f"Missing model_inventory metadata for {subset}/{model_dir.name}. "
            "RQ analyses require model_inventory.csv and do not infer model/framework metadata from directory names."
        )
    missing = []
    if not metadata.framework:
        missing.append("agent_framework")
    if not metadata.llm_family:
        missing.append("llm_family")
    if not metadata.llm_series:
        missing.append("llm_series")
    if not metadata.model_name_normalized:
        missing.append("model_name_normalized")
    if not metadata.format_type:
        missing.append("format_type")
    if missing:
        raise ValueError(
            f"Incomplete model_inventory metadata for {subset}/{model_dir.name}: missing {', '.join(missing)}"
        )
    return metadata


def load_model_record(
    subset: str,
    model_dir: Path,
    metadata: Optional[ModelMetadata] = None,
) -> Optional[ModelRecord]:
    traj_files = sorted(p for p in model_dir.glob("*.json") if p.name != "_summary.json")
    if not traj_files:
        return None

    trajectories = [load_trajectory_file(path) for path in traj_files]
    metadata = validate_model_metadata(subset, model_dir, metadata)
    format_type = metadata.format_type
    framework = metadata.framework
    architecture = infer_architecture(subset, framework, format_type, model_directory=model_dir.name)
    llm_family = metadata.llm_family
    llm_series = metadata.llm_series
    model_name_normalized = metadata.model_name_normalized

    resolved_count = sum(1 for traj in trajectories if traj.get("resolved", False))
    zero_turn = sum(1 for traj in trajectories if not traj.get("turns"))
    total_turns = 0
    action_counts = Counter()
    first_modification: List[float] = []
    first_test: List[float] = []
    transition_points: List[float] = []
    error_rates: List[float] = []
    cascade_rate_count = 0
    recoveries = 0
    test_frequency: List[float] = []
    repetition_rates: List[float] = []
    efficiency_ratios: List[float] = []
    late_stage_entropies: List[float] = []
    mean_cascade_lengths: List[float] = []

    for traj in trajectories:
        metrics = compute_trajectory_metrics(traj)
        total_turns += metrics.turns
        action_counts.update(metrics.action_counts)
        first_modification.append(metrics.first_modification_timing)
        first_test.append(metrics.first_test_timing)
        transition_points.append(metrics.transition_point)
        error_rates.append(metrics.error_rate)
        if any(length >= 3 for length in metrics.cascade_lengths):
            cascade_rate_count += 1
        if metrics.recovery:
            recoveries += 1
        test_frequency.append(metrics.test_frequency)
        repetition_rates.append(metrics.repetition_rate)
        efficiency_ratios.append(metrics.efficiency_ratio)
        late_stage_entropies.append(metrics.late_stage_entropy)
        mean_cascade_lengths.append(safe_mean(metrics.cascade_lengths))

    unknown_rate = (action_counts["unknown"] / total_turns) if total_turns else 0.0

    return ModelRecord(
        subset=subset,
        model_name=model_dir.name,
        model_name_normalized=model_name_normalized,
        framework=framework,
        architecture=architecture,
        llm_family=llm_family,
        llm_series=llm_series,
        format_type=format_type,
        total_trajectories=len(trajectories),
        total_turns=total_turns,
        resolved_count=resolved_count,
        resolution_rate=resolved_count / len(trajectories),
        unknown_rate=unknown_rate,
        zero_turn_trajectories=zero_turn,
        mean_turns=(total_turns / len(trajectories)) if trajectories else 0.0,
        exploration_ratio=(action_counts["exploration"] / total_turns) if total_turns else 0.0,
        modification_ratio=(action_counts["modification"] / total_turns) if total_turns else 0.0,
        test_ratio=(action_counts["test"] / total_turns) if total_turns else 0.0,
        navigation_ratio=(action_counts["navigation"] / total_turns) if total_turns else 0.0,
        utility_ratio=(action_counts["utility"] / total_turns) if total_turns else 0.0,
        first_modification_timing=safe_mean(first_modification, default=1.0),
        first_test_timing=safe_mean(first_test, default=1.0),
        transition_point=safe_mean(transition_points, default=1.0),
        error_rate=safe_mean(error_rates),
        cascade_rate=(cascade_rate_count / len(trajectories)) if trajectories else 0.0,
        recovery_rate=(recoveries / max(cascade_rate_count, 1)) if cascade_rate_count else 0.0,
        test_frequency=safe_mean(test_frequency),
        repetition_rate=safe_mean(repetition_rates),
        efficiency_ratio=safe_mean(efficiency_ratios),
        late_stage_entropy=safe_mean(late_stage_entropies),
        mean_cascade_length=safe_mean(mean_cascade_lengths),
        metadata_only_rate=(zero_turn / len(trajectories)) if trajectories else 0.0,
        valid_for_action_analysis=total_turns > 0 and unknown_rate <= MAX_UNKNOWN_RATE_FOR_ACTION_ANALYSIS,
    )


def load_model_records(
    parsed_dir: Path,
    subset: Optional[str] = None,
    model_metadata: Optional[Dict[Tuple[str, str], ModelMetadata]] = None,
    cache_dir: Optional[Path] = None,
    inventory_csv_path: Optional[Path] = None,
) -> List[ModelRecord]:
    cache_dir = cache_dir or (parsed_dir.parent / "results" / "auxiliary" / "cache")
    cache_path = cache_dir / f"model_records_{cache_subset_name(subset)}.json"
    source_state = build_model_records_source_state(parsed_dir, subset, inventory_csv_path)
    cached = load_model_records_cache(cache_path, source_state)
    if cached is not None:
        print(f"[cache] Loaded model records from {cache_path}", flush=True)
        return cached

    records: List[ModelRecord] = []
    for subset_name, model_dir in iter_parsed_model_dirs(parsed_dir, subset=subset):
        metadata = model_metadata.get((subset_name, model_dir.name)) if model_metadata else None
        record = load_model_record(subset_name, model_dir, metadata=metadata)
        if record is not None:
            records.append(record)
    write_model_records_cache(cache_path, source_state, records)
    print(f"[cache] Wrote model records cache to {cache_path}", flush=True)
    return records


def eta_squared(values: Sequence[float], groups: Sequence[str]) -> float:
    if not values or len(set(groups)) < 2:
        return 0.0
    overall_mean = float(np.mean(values))
    ss_between = 0.0
    ss_total = float(np.sum((np.array(values, dtype=float) - overall_mean) ** 2))
    if ss_total == 0:
        return 0.0
    grouped: Dict[str, List[float]] = defaultdict(list)
    for value, group in zip(values, groups):
        grouped[group].append(float(value))
    for group_values in grouped.values():
        group_mean = float(np.mean(group_values))
        ss_between += len(group_values) * ((group_mean - overall_mean) ** 2)
    return ss_between / ss_total


def kruskal_pvalue(values: Sequence[float], groups: Sequence[str]) -> float:
    grouped: Dict[str, List[float]] = defaultdict(list)
    for value, group in zip(values, groups):
        grouped[group].append(float(value))
    valid = [group_values for group_values in grouped.values() if len(group_values) >= 2]
    if len(valid) < 2:
        return 1.0
    try:
        return float(stats.kruskal(*valid).pvalue)
    except ValueError:
        return 1.0


def signed_cramers_v(table: np.ndarray) -> float:
    chi2, _, _, _ = stats.chi2_contingency(table, correction=False)
    n = table.sum()
    if n == 0:
        return 0.0
    rows, cols = table.shape
    denom = n * max(min(rows - 1, cols - 1), 1)
    v = math.sqrt(max(chi2 / denom, 0.0))
    resolved_pattern_rate = table[1, 1] / max(table[1].sum(), 1)
    unresolved_pattern_rate = table[0, 1] / max(table[0].sum(), 1)
    return v if resolved_pattern_rate >= unresolved_pattern_rate else -v


def bootstrap_values(
    items: Sequence[Any],
    fn: Callable[[Sequence[Any]], float],
    n_boot: int = BOOTSTRAP_ITERATIONS,
    seed: int = 42,
) -> List[float]:
    if len(items) <= 1:
        return []
    rng = np.random.default_rng(seed)
    values: List[float] = []
    for _ in range(n_boot):
        sample_idx = rng.integers(0, len(items), len(items))
        sample = [items[idx] for idx in sample_idx]
        values.append(float(fn(sample)))
    return values


def bootstrap_ci(
    items: Sequence[Any],
    fn: Callable[[Sequence[Any]], float],
    n_boot: int = BOOTSTRAP_ITERATIONS,
    seed: int = 42,
) -> Tuple[float, float]:
    return safe_percentile_interval(bootstrap_values(items, fn, n_boot=n_boot, seed=seed))


def contingency_from_rows(rows: Sequence[Dict[str, Any]], key: str) -> np.ndarray:
    return np.array(
        [
            [
                sum((not bool(row["resolved"])) and (not bool(row[key])) for row in rows),
                sum((not bool(row["resolved"])) and bool(row[key]) for row in rows),
            ],
            [
                sum(bool(row["resolved"]) and (not bool(row[key])) for row in rows),
                sum(bool(row["resolved"]) and bool(row[key]) for row in rows),
            ],
        ],
        dtype=float,
    )


def effect_from_rows(rows: Sequence[Dict[str, Any]], key: str) -> float:
    table = contingency_from_rows(rows, key)
    if table.sum() == 0 or np.any(table.sum(axis=0) == 0) or np.any(table.sum(axis=1) == 0):
        return 0.0
    return signed_cramers_v(table)


def weighted_i2(effect_sizes: Sequence[float], variances: Sequence[float]) -> Tuple[float, float]:
    if len(effect_sizes) < 2 or len(variances) != len(effect_sizes):
        return 0.0, 0.0
    weights = np.array([1.0 / max(var, 1e-9) for var in variances], dtype=float)
    effects = np.array(effect_sizes, dtype=float)
    pooled = float(np.average(effects, weights=weights))
    q = float(np.sum(weights * ((effects - pooled) ** 2)))
    df = len(effect_sizes) - 1
    if q <= 0:
        return 0.0, q
    return max(0.0, ((q - df) / q) * 100.0), q


def weighted_i2_bootstrap(
    effect_bootstraps: Dict[str, Sequence[float]],
    n_boot: int = BOOTSTRAP_ITERATIONS,
    seed: int = 42,
) -> Tuple[float, float]:
    if len(effect_bootstraps) < 2:
        return 0.0, 0.0
    rng = np.random.default_rng(seed)
    values: List[float] = []
    group_items = [(name, np.array(samples, dtype=float)) for name, samples in effect_bootstraps.items() if len(samples) >= 2]
    if len(group_items) < 2:
        return 0.0, 0.0
    for _ in range(n_boot):
        effects = []
        variances = []
        for _, samples in group_items:
            sampled_effect = float(samples[rng.integers(0, len(samples))])
            effects.append(sampled_effect)
            variances.append(max(float(np.var(samples, ddof=1)), 1e-6))
        i2, _ = weighted_i2(effects, variances)
        values.append(i2)
    return safe_percentile_interval(values)


def bonferroni_corrected_pvalue(pvalue: float, tests: int) -> float:
    return min(1.0, pvalue * tests)


def turns_per_resolution(record: ModelRecord) -> float:
    return (record.total_turns / record.resolved_count) if record.resolved_count else record.mean_turns


def resolution_preservation_under_budget(model_dir: Path, budget: int) -> float:
    traj_files = sorted(p for p in model_dir.glob("*.json") if p.name != "_summary.json")
    trajectories = [load_trajectory_file(path) for path in traj_files]
    resolved = [traj for traj in trajectories if traj.get("resolved", False)]
    if not resolved:
        return 0.0
    within_budget = sum(1 for traj in resolved if len(normalize_turns(traj)) <= budget)
    return within_budget / len(resolved)


def build_model_dir_lookup(parsed_dir: Path, subset: Optional[str] = None) -> Dict[Tuple[str, str], Path]:
    return {(subset_name, model_dir.name): model_dir for subset_name, model_dir in iter_parsed_model_dirs(parsed_dir, subset=subset)}


def standardize_matrix(matrix: np.ndarray) -> np.ndarray:
    if matrix.size == 0:
        return matrix
    means = np.mean(matrix, axis=0)
    stds = np.std(matrix, axis=0)
    stds = np.where(stds == 0.0, 1.0, stds)
    return (matrix - means) / stds


def silhouette_score(matrix: np.ndarray, labels: Sequence[int]) -> float:
    if len(matrix) < 3 or len(set(labels)) < 2:
        return 0.0
    dists = distance.squareform(distance.pdist(matrix, metric="euclidean"))
    scores: List[float] = []
    labels_list = list(labels)
    for idx, label in enumerate(labels_list):
        same = [j for j, other in enumerate(labels_list) if other == label and j != idx]
        other_clusters = sorted(set(labels_list) - {label})
        if not same or not other_clusters:
            continue
        a = float(np.mean([dists[idx, j] for j in same]))
        b = min(float(np.mean([dists[idx, j] for j, other in enumerate(labels_list) if other == cluster])) for cluster in other_clusters)
        denom = max(a, b, 1e-9)
        scores.append((b - a) / denom)
    return safe_mean(scores)


def adjusted_rand_index(labels_a: Sequence[int], labels_b: Sequence[int]) -> float:
    if len(labels_a) != len(labels_b) or not labels_a:
        return 0.0
    n = len(labels_a)
    table: Dict[Tuple[int, int], int] = Counter(zip(labels_a, labels_b))
    a_counts = Counter(labels_a)
    b_counts = Counter(labels_b)
    sum_comb_table = sum(count * (count - 1) // 2 for count in table.values())
    sum_comb_a = sum(count * (count - 1) // 2 for count in a_counts.values())
    sum_comb_b = sum(count * (count - 1) // 2 for count in b_counts.values())
    total_comb = n * (n - 1) // 2
    if total_comb == 0:
        return 0.0
    expected = (sum_comb_a * sum_comb_b) / total_comb
    max_index = 0.5 * (sum_comb_a + sum_comb_b)
    denom = max_index - expected
    if denom == 0:
        return 0.0
    return float((sum_comb_table - expected) / denom)


def kmeans_with_model_selection(
    feature_rows: Sequence[Dict[str, Any]],
    feature_names: Sequence[str],
    k_values: Sequence[int] = (2, 3, 4, 5, 6),
    n_boot: int = 100,
    seed: int = 42,
) -> Dict[str, Any]:
    if len(feature_rows) < 3:
        return {
            "selected_k": 1,
            "silhouette": 0.0,
            "stability_ari": 0.0,
            "labels": [0 for _ in feature_rows],
            "feature_names": list(feature_names),
            "linkage_rows": [],
        }

    matrix = np.array([[float(row[name]) for name in feature_names] for row in feature_rows], dtype=float)
    z = standardize_matrix(matrix)
    linkage = hierarchy.linkage(z, method="ward")
    linkage_rows = [
        {
            "left": int(a),
            "right": int(b),
            "distance": round(float(dist), 6),
            "count": int(count),
        }
        for a, b, dist, count in linkage
    ]

    best_k = 2
    best_labels: List[int] = [0 for _ in feature_rows]
    best_silhouette = -1.0
    rng = np.random.default_rng(seed)

    for k in k_values:
        if k >= len(feature_rows):
            continue
        for _ in range(5):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                centroids, labels = vq.kmeans2(z, k, minit="points", iter=50)
            _ = centroids
            if len(set(labels.tolist())) != k:
                continue
            score = silhouette_score(z, labels.tolist())
            if score > best_silhouette:
                best_silhouette = score
                best_k = k
                best_labels = labels.tolist()

    stability_scores: List[float] = []
    for _ in range(n_boot):
        sample_idx = rng.integers(0, len(z), len(z))
        sample = z[sample_idx]
        centroids = None
        for _attempt in range(5):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                candidate_centroids, candidate_labels = vq.kmeans2(sample, best_k, minit="points", iter=30)
            if len(set(candidate_labels.tolist())) == best_k:
                centroids = candidate_centroids
                break
        if centroids is None:
            continue
        reassigned = distance.cdist(z, centroids, metric="euclidean").argmin(axis=1).tolist()
        stability_scores.append(adjusted_rand_index(best_labels, reassigned))

    return {
        "selected_k": best_k,
        "silhouette": round(best_silhouette, 4),
        "stability_ari": round(safe_mean(stability_scores), 4),
        "labels": best_labels,
        "feature_names": list(feature_names),
        "linkage_rows": linkage_rows,
    }


def two_way_rank_anova(values: Sequence[float], factor_a: Sequence[str], factor_b: Sequence[str]) -> Dict[str, float]:
    if not values or len(set(factor_a)) < 2 or len(set(factor_b)) < 2:
        return {
            "eta_squared_a": 0.0,
            "eta_squared_b": 0.0,
            "eta_squared_interaction": 0.0,
            "f_a": 0.0,
            "f_b": 0.0,
            "f_interaction": 0.0,
            "p_a": 1.0,
            "p_b": 1.0,
            "p_interaction": 1.0,
        }

    ranked = stats.rankdata(np.array(values, dtype=float))
    grand_mean = float(np.mean(ranked))

    a_levels = sorted(set(factor_a))
    b_levels = sorted(set(factor_b))
    a_groups: Dict[str, List[float]] = defaultdict(list)
    b_groups: Dict[str, List[float]] = defaultdict(list)
    cell_groups: Dict[Tuple[str, str], List[float]] = defaultdict(list)
    for value, a_level, b_level in zip(ranked, factor_a, factor_b):
        a_groups[a_level].append(float(value))
        b_groups[b_level].append(float(value))
        cell_groups[(a_level, b_level)].append(float(value))

    ss_total = float(np.sum((ranked - grand_mean) ** 2))
    if ss_total == 0.0:
        return {
            "eta_squared_a": 0.0,
            "eta_squared_b": 0.0,
            "eta_squared_interaction": 0.0,
            "f_a": 0.0,
            "f_b": 0.0,
            "f_interaction": 0.0,
            "p_a": 1.0,
            "p_b": 1.0,
            "p_interaction": 1.0,
        }

    ss_a = sum(len(group) * ((safe_mean(group) - grand_mean) ** 2) for group in a_groups.values())
    ss_b = sum(len(group) * ((safe_mean(group) - grand_mean) ** 2) for group in b_groups.values())
    ss_ab = 0.0
    for (a_level, b_level), group in cell_groups.items():
        cell_mean = safe_mean(group)
        a_mean = safe_mean(a_groups[a_level])
        b_mean = safe_mean(b_groups[b_level])
        ss_ab += len(group) * ((cell_mean - a_mean - b_mean + grand_mean) ** 2)

    ss_error = max(0.0, ss_total - ss_a - ss_b - ss_ab)
    df_a = max(len(a_levels) - 1, 1)
    df_b = max(len(b_levels) - 1, 1)
    df_ab = max(df_a * df_b, 1)
    df_error = max(len(values) - (len(a_levels) * len(b_levels)), 1)

    ms_error = ss_error / df_error if df_error else 0.0
    f_a = (ss_a / df_a) / ms_error if ms_error else 0.0
    f_b = (ss_b / df_b) / ms_error if ms_error else 0.0
    f_ab = (ss_ab / df_ab) / ms_error if ms_error else 0.0

    return {
        "eta_squared_a": ss_a / ss_total,
        "eta_squared_b": ss_b / ss_total,
        "eta_squared_interaction": ss_ab / ss_total,
        "f_a": float(f_a),
        "f_b": float(f_b),
        "f_interaction": float(f_ab),
        "p_a": float(stats.f.sf(f_a, df_a, df_error)) if ms_error else 1.0,
        "p_b": float(stats.f.sf(f_b, df_b, df_error)) if ms_error else 1.0,
        "p_interaction": float(stats.f.sf(f_ab, df_ab, df_error)) if ms_error else 1.0,
    }


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)


def write_csv(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        with open(path, "w", encoding="utf-8") as handle:
            handle.write("")
        return
    fieldnames = list(rows[0].keys())
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def records_to_rows(records: Sequence[ModelRecord]) -> List[Dict[str, Any]]:
    return [asdict(record) for record in records]


def resolve_model_inventory_path(*results_dirs: Optional[Path]) -> Optional[Path]:
    seen: set[Path] = set()
    for results_dir in results_dirs:
        if not results_dir:
            continue
        resolved = results_dir.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        candidates = [
            results_dir / "metadata" / "model_inventory.csv",
            results_dir / "model_inventory.csv",
        ]
        for csv_path in candidates:
            if csv_path.exists():
                return csv_path
    return None


def build_model_records_source_state(
    parsed_dir: Path,
    subset: Optional[str],
    inventory_csv_path: Optional[Path],
) -> Dict[str, Any]:
    json_file_count = 0
    latest_json_mtime = 0.0
    model_dir_count = 0

    for _, model_dir in iter_parsed_model_dirs(parsed_dir, subset=subset):
        model_dir_count += 1
        for path in model_dir.glob("*.json"):
            json_file_count += 1
            try:
                latest_json_mtime = max(latest_json_mtime, path.stat().st_mtime_ns / 1_000_000_000.0)
            except OSError:
                continue

    inventory_mtime = 0.0
    inventory_path_str = ""
    if inventory_csv_path and inventory_csv_path.exists():
        inventory_path_str = str(inventory_csv_path.resolve())
        try:
            inventory_mtime = inventory_csv_path.stat().st_mtime_ns / 1_000_000_000.0
        except OSError:
            inventory_mtime = 0.0

    return {
        "cache_version": 2,
        "parsed_dir": str(parsed_dir.resolve()),
        "subset": cache_subset_name(subset),
        "model_dir_count": model_dir_count,
        "json_file_count": json_file_count,
        "latest_json_mtime": round(latest_json_mtime, 6),
        "inventory_csv_path": inventory_path_str,
        "inventory_mtime": round(inventory_mtime, 6),
    }


def load_model_records_cache(cache_path: Path, source_state: Dict[str, Any]) -> Optional[List[ModelRecord]]:
    if not cache_path.exists():
        return None
    try:
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if payload.get("source_state") != source_state:
        return None
    rows = payload.get("records", []) or []
    try:
        return [ModelRecord(**row) for row in rows]
    except TypeError:
        return None


def write_model_records_cache(cache_path: Path, source_state: Dict[str, Any], records: Sequence[ModelRecord]) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "source_state": source_state,
        "records": records_to_rows(records),
    }
    with open(cache_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False)


def load_model_inventory(*results_dirs: Optional[Path]) -> Dict[Tuple[str, str], ModelMetadata]:
    inventory: Dict[Tuple[str, str], ModelMetadata] = {}
    seen: set[Path] = set()
    for results_dir in results_dirs:
        if not results_dir:
            continue
        resolved = results_dir.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        candidates = [
            results_dir / "metadata" / "model_inventory.csv",
            results_dir / "model_inventory.csv",
        ]
        for csv_path in candidates:
            if not csv_path.exists():
                continue
            with open(csv_path, encoding="utf-8") as handle:
                for row in csv.DictReader(handle):
                    inventory[(row["subset"], row["model_directory"])] = ModelMetadata(
                        framework=row.get("agent_framework", "") or "",
                        llm_family=row.get("llm_family", "") or "",
                        llm_series=row.get("llm_series", "") or "",
                        model_name_normalized=row.get("model_name_normalized", "") or "",
                        format_type=row.get("format_type", "") or "",
                    )
            if inventory:
                return inventory
    return inventory


def load_quality_tiers(*results_dirs: Optional[Path]) -> Dict[Tuple[str, str], str]:
    tiers: Dict[Tuple[str, str], str] = {}
    seen: set[Path] = set()
    for results_dir in results_dirs:
        if not results_dir:
            continue
        resolved = results_dir.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        csv_path = results_dir / "research_ready_data_list.csv"
        if not csv_path.exists():
            continue
        with open(csv_path, encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                tiers[(row["subset"], row["model_name"])] = row["tier"]
        if tiers:
            return tiers
    return tiers


def filter_records(
    records: Sequence[ModelRecord],
    subset: Optional[str] = None,
    include_zero_turn: bool = False,
    quality_tiers: Optional[Dict[Tuple[str, str], str]] = None,
    allowed_tiers: Optional[Sequence[str]] = None,
    require_action_reliable: bool = False,
    exclude_unknown_format: bool = False,
    max_unknown_rate: float = DEFAULT_UNKNOWN_RATE_THRESHOLD,
) -> List[ModelRecord]:
    filtered: List[ModelRecord] = []
    for record in records:
        if subset and record.subset != subset:
            continue
        if not include_zero_turn and record.total_turns == 0:
            continue
        if quality_tiers and allowed_tiers:
            tier = quality_tiers.get((record.subset, record.model_name))
            if tier not in allowed_tiers:
                continue
        if exclude_unknown_format and record.format_type == "unknown":
            continue
        if require_action_reliable:
            if record.total_turns == 0:
                continue
            if record.unknown_rate > max_unknown_rate:
                continue
        filtered.append(record)
    return filtered


def resolve_subset_arg(subset: str) -> Optional[str]:
    if subset in ("both", "all", None):
        return None
    return subset


# ---------------------------------------------------------------------------
# CFG (Control-Flow Graph) metric utilities
# ---------------------------------------------------------------------------

CFG_METRICS: List[str] = [
    "motif_entropy",
    "transition_entropy",
    "self_loop_rate",
    "revisit_rate",
    "backtrack_rate",
    "post_error_motif_ratio",
]


def load_cfg_metrics(
    output_dir: Path,
    fallback_dir: Optional[Path] = None,
) -> Dict[Tuple[str, str, str], Dict[str, float]]:
    """Load trajectory_cfg_metrics.csv and return a dict keyed by (subset, model_name, instance_id).

    Each value is a dict mapping CFG metric names to float values, plus a ``resolved`` bool.
    Returns an empty dict if the file is not found.
    """
    candidates = [
        output_dir / "trajectory_cfg" / "trajectory_cfg_metrics.csv",
    ]
    if fallback_dir is not None:
        candidates.append(fallback_dir / "trajectory_cfg" / "trajectory_cfg_metrics.csv")

    csv_path: Optional[Path] = None
    for candidate in candidates:
        if candidate.is_file():
            csv_path = candidate
            break
    if csv_path is None:
        return {}

    result: Dict[Tuple[str, str, str], Dict[str, float]] = {}
    with open(csv_path, "r", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            subset = row.get("subset", "")
            model_name = row.get("model_name", "")
            instance_id = row.get("instance_id", "")
            if not subset or not model_name or not instance_id:
                continue
            metrics: Dict[str, float] = {}
            for metric in CFG_METRICS:
                raw = row.get(metric, "")
                try:
                    metrics[metric] = float(raw)
                except (ValueError, TypeError):
                    metrics[metric] = 0.0
            # Parse resolved column (handles "True"/"False", "1"/"0", etc.)
            resolved_raw = row.get("resolved", "False")
            metrics["resolved"] = 1.0 if resolved_raw in ("True", "true", "1", "1.0") else 0.0
            # Store architecture/framework/llm_family for downstream grouping
            metrics["_architecture"] = row.get("architecture", "")  # type: ignore[assignment]
            metrics["_framework"] = row.get("framework", "")  # type: ignore[assignment]
            metrics["_llm_family"] = row.get("llm_family", "")  # type: ignore[assignment]
            result[(subset, model_name, instance_id)] = metrics
    return result


def aggregate_cfg_by_model(
    cfg_data: Dict[Tuple[str, str, str], Dict[str, float]],
) -> Dict[Tuple[str, str], Dict[str, float]]:
    """Group CFG trajectory data by (subset, model_name) and compute mean values.

    Returns a dict keyed by (subset, model_name) with mean CFG metric values.
    """
    groups: Dict[Tuple[str, str], List[Dict[str, float]]] = defaultdict(list)
    for (subset, model_name, _instance_id), metrics in cfg_data.items():
        groups[(subset, model_name)].append(metrics)

    result: Dict[Tuple[str, str], Dict[str, float]] = {}
    for key, items in groups.items():
        aggregated: Dict[str, float] = {}
        for metric in CFG_METRICS:
            values = [item[metric] for item in items]
            aggregated[metric] = float(np.mean(values)) if values else 0.0
        aggregated["resolved_rate"] = float(np.mean([item["resolved"] for item in items])) if items else 0.0
        aggregated["trajectory_count"] = float(len(items))
        # Preserve string metadata from the first item
        aggregated["_architecture"] = items[0].get("_architecture", "")  # type: ignore[assignment]
        aggregated["_framework"] = items[0].get("_framework", "")  # type: ignore[assignment]
        aggregated["_llm_family"] = items[0].get("_llm_family", "")  # type: ignore[assignment]
        result[key] = aggregated
    return result

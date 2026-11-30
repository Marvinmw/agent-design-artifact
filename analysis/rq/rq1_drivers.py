#!/usr/bin/env python3
"""RQ1: framework design vs. LLM capability.

Investigates what drives behavioral differences across agent configurations:
interaction protocol (framework design) or LLM capability. Uses multi-tracer
natural experiments, controlled single-framework baselines, and factorial
analysis to decompose behavioral variance.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import sys
from typing import Dict, List, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from analysis.rq.common import (
    CFG_METRICS,
    DEFAULT_UNKNOWN_RATE_THRESHOLD,
    BOOTSTRAP_ITERATIONS,
    ModelRecord,
    aggregate_cfg_by_model,
    bootstrap_ci,
    compute_trajectory_metrics,
    eta_squared,
    filter_records,
    kmeans_with_model_selection,
    kruskal_pvalue,
    load_cfg_metrics,
    load_model_inventory,
    load_model_records,
    load_quality_tiers,
    load_trajectory_file,
    records_to_rows,
    resolve_model_inventory_path,
    resolve_subset_arg,
    two_way_rank_anova,
    write_csv,
    write_json,
)


RQ1_FEATURES = [
    "exploration_ratio",
    "modification_ratio",
    "test_ratio",
    "navigation_ratio",
    "utility_ratio",
    "mean_turns",
    "first_modification_timing",
    "first_test_timing",
    "transition_point",
    "error_rate",
    "cascade_rate",
    "recovery_rate",
    "resolution_rate",
    "test_frequency",
    "repetition_rate",
]

def _is_claude_4_sonnet(r: "ModelRecord") -> bool:
    """Match Claude 4 Sonnet across all directory naming conventions.

    Covers: claude-4-sonnet-20250514, claude-4-sonnet, claude_4_sonnet,
    claude-sonnet-4-20250514. Excludes Claude 4.5 and Claude 4 Opus.
    """
    return r.model_name_normalized == "claude-4-sonnet"


def _is_claude_3_5_sonnet(r: "ModelRecord") -> bool:
    """Match Claude 3.5 Sonnet across all directory naming conventions.

    Covers: claude-3-5-sonnet-20241022, claude-3.5-sonnet-20241022,
    claude-3-5-sonnet (no date), claude3.5sonnet, sonnet-20241022 (OpenHands).
    Excludes Claude 3-7/4/opus entries.
    """
    return r.model_name_normalized == "claude-3.5-sonnet"


TRACER_RULES = [
    ("claude_4_sonnet", _is_claude_4_sonnet),
    ("claude_3_5_sonnet", _is_claude_3_5_sonnet),
    ("gpt_4o_2024", lambda r: r.model_name_normalized == "gpt-4o"),
]

RQ1_BOOTSTRAP_SEED = 42
RQ1_PERMUTATION_ITERATIONS = 2000


def log(message: str) -> None:
    print(f"[RQ1] {message}", flush=True)


def _factorial_llm_group(record: "ModelRecord") -> str | None:
    series = record.llm_series
    if series == "claude-4-sonnet":
        return "claude_4_sonnet"
    if series == "claude-3.5-sonnet":
        return "claude_3_5_sonnet"
    if series == "gpt-4o":
        return "gpt_4o"
    return None


def dataset_by_architecture(records: Sequence[ModelRecord]) -> List[Dict[str, object]]:
    grouped: Dict[str, List[ModelRecord]] = defaultdict(list)
    for record in records:
        grouped[record.architecture].append(record)

    rows: List[Dict[str, object]] = []
    total_trajectories = sum(record.total_trajectories for record in records)
    total_resolved = sum(record.resolved_count for record in records)
    for architecture, group in sorted(grouped.items()):
        frameworks = {record.framework for record in group}
        rows.append(
            {
                "architecture": architecture,
                "frameworks": len(frameworks),
                "models": len(group),
                "trajectories": sum(record.total_trajectories for record in group),
                "turns": sum(record.total_turns for record in group),
                "resolution_rate": round(
                    sum(record.resolved_count for record in group) / max(sum(record.total_trajectories for record in group), 1),
                    4,
                ),
            }
        )
    rows.append(
        {
            "architecture": "overall",
            "frameworks": len({record.framework for record in records}),
            "models": len(records),
            "trajectories": total_trajectories,
            "turns": sum(record.total_turns for record in records),
            "resolution_rate": round(total_resolved / max(total_trajectories, 1), 4),
        }
    )
    return rows


def tracer_rows(records: Sequence[ModelRecord]) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for tracer_name, rule in TRACER_RULES:
        tracer_records = [record for record in records if record.subset == "verified" and rule(record)]
        if len({record.framework for record in tracer_records}) < 5:
            continue
        rows.append(
            {
                "tracer": tracer_name,
                "frameworks": len({record.framework for record in tracer_records}),
                "models": len(tracer_records),
                "trajectories": sum(record.total_trajectories for record in tracer_records),
                "architectures": "|".join(sorted({record.architecture for record in tracer_records})),
            }
        )
    return rows


def tracer_variance_rows(records: Sequence[ModelRecord]) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    verified = [record for record in records if record.subset == "verified"]
    for tracer_name, rule in TRACER_RULES:
        tracer_records = [record for record in verified if rule(record)]
        if len(tracer_records) < 5 or len({record.framework for record in tracer_records}) < 5:
            continue
        for feature in RQ1_FEATURES:
            tracer_values = [float(getattr(record, feature)) for record in tracer_records]
            framework_groups = [record.framework for record in tracer_records]
            all_values = [float(getattr(record, feature)) for record in verified]
            tracer_between = float(
                np.var(
                    [
                        float(np.mean([float(getattr(record, feature)) for record in tracer_records if record.framework == framework]))
                        for framework in sorted(set(framework_groups))
                    ]
                )
            ) if tracer_records else 0.0
            all_variance = float(np.var(all_values)) if all_values else 0.0
            rows.append(
                {
                    "tracer": tracer_name,
                    "feature": feature,
                    "framework_eta_squared": round(eta_squared(tracer_values, framework_groups), 4),
                    "framework_kruskal_pvalue": round(kruskal_pvalue(tracer_values, framework_groups), 6),
                    "framework_effect_ratio": round((tracer_between / all_variance), 4) if all_variance else 0.0,
                }
            )
    return rows


def _sign_flip_permutation_pvalue(
    differences: Sequence[float],
    n_permutations: int = RQ1_PERMUTATION_ITERATIONS,
    seed: int = RQ1_BOOTSTRAP_SEED,
) -> float:
    if len(differences) < 2:
        return 1.0
    observed = abs(float(np.mean(differences)))
    rng = np.random.default_rng(seed)
    count = 0
    items = np.array(differences, dtype=float)
    for _ in range(n_permutations):
        signs = rng.choice([-1.0, 1.0], size=len(items))
        permuted = items * signs
        if abs(float(np.mean(permuted))) >= observed - 1e-12:
            count += 1
    return (count + 1) / (n_permutations + 1)


def _mean_abs_pairwise_difference(values: Sequence[float]) -> float:
    pairs = [abs(a - b) for a, b in combinations(values, 2)]
    if not pairs:
        return 0.0
    return float(np.mean(pairs))


def _median_abs_pairwise_difference(values: Sequence[float]) -> float:
    pairs = [abs(a - b) for a, b in combinations(values, 2)]
    if not pairs:
        return 0.0
    return float(np.median(pairs))


def tracer_pairwise_difference_rows(records: Sequence[ModelRecord]) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    verified = [record for record in records if record.subset == "verified"]
    pairwise_by_feature: Dict[tuple[str, str, str], List[Dict[str, object]]] = defaultdict(list)
    for tracer_name, rule in TRACER_RULES:
        tracer_records = [record for record in verified if rule(record)]
        frameworks = sorted({record.framework for record in tracer_records})
        if len(frameworks) < 5:
            continue
        framework_records = {record.framework: record for record in tracer_records}
        for framework_a, framework_b in combinations(frameworks, 2):
            record_a = framework_records[framework_a]
            record_b = framework_records[framework_b]
            for feature in RQ1_FEATURES:
                pairwise_by_feature[(framework_a, framework_b, feature)].append(
                    {
                        "tracer": tracer_name,
                        "difference": float(getattr(record_a, feature)) - float(getattr(record_b, feature)),
                    }
                )

    for (framework_a, framework_b, feature), items in sorted(pairwise_by_feature.items()):
        if len(items) < 2:
            continue
        diffs = [float(item["difference"]) for item in items]
        abs_diffs = [abs(diff) for diff in diffs]
        mean_diff_ci_lower, mean_diff_ci_upper = bootstrap_ci(
            diffs,
            lambda sample: float(np.mean(sample)) if sample else 0.0,
            n_boot=BOOTSTRAP_ITERATIONS,
            seed=RQ1_BOOTSTRAP_SEED,
        )
        mean_abs_ci_lower, mean_abs_ci_upper = bootstrap_ci(
            abs_diffs,
            lambda sample: float(np.mean(sample)) if sample else 0.0,
            n_boot=BOOTSTRAP_ITERATIONS,
            seed=RQ1_BOOTSTRAP_SEED,
        )
        median_abs_ci_lower, median_abs_ci_upper = bootstrap_ci(
            abs_diffs,
            lambda sample: float(np.median(sample)) if sample else 0.0,
            n_boot=BOOTSTRAP_ITERATIONS,
            seed=RQ1_BOOTSTRAP_SEED,
        )
        rows.append(
            {
                "framework_a": framework_a,
                "framework_b": framework_b,
                "feature": feature,
                "paired_tracers": len(items),
                "tracers": "|".join(sorted(item["tracer"] for item in items)),
                "mean_pair_diff": round(float(np.mean(diffs)), 4),
                "mean_pair_diff_ci_lower": round(mean_diff_ci_lower, 4),
                "mean_pair_diff_ci_upper": round(mean_diff_ci_upper, 4),
                "mean_abs_pair_diff": round(float(np.mean(abs_diffs)), 4),
                "median_abs_pair_diff": round(float(np.median(abs_diffs)), 4),
                "mean_abs_pair_diff_ci_lower": round(mean_abs_ci_lower, 4),
                "mean_abs_pair_diff_ci_upper": round(mean_abs_ci_upper, 4),
                "median_abs_pair_diff_ci_lower": round(median_abs_ci_lower, 4),
                "median_abs_pair_diff_ci_upper": round(median_abs_ci_upper, 4),
                "sign_consistency": round(abs(sum(1 if diff > 0 else -1 if diff < 0 else 0 for diff in diffs)) / max(len(diffs), 1), 4),
                "permutation_pvalue": round(
                    _sign_flip_permutation_pvalue(
                        diffs,
                        n_permutations=RQ1_PERMUTATION_ITERATIONS,
                        seed=RQ1_BOOTSTRAP_SEED,
                    ),
                    6,
                ),
            }
        )
    return rows


def effect_size_bootstrap_rows(records: Sequence[ModelRecord]) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    verified = [record for record in records if record.subset == "verified"]
    for tracer_name, rule in TRACER_RULES:
        tracer_records = [record for record in verified if rule(record)]
        if len(tracer_records) < 5 or len({record.framework for record in tracer_records}) < 5:
            continue
        for feature in RQ1_FEATURES:
            values = [float(getattr(record, feature)) for record in tracer_records]
            groups = [record.framework for record in tracer_records]
            eta_ci_lower, eta_ci_upper = bootstrap_ci(
                list(zip(values, groups)),
                lambda sample: eta_squared([item[0] for item in sample], [item[1] for item in sample]),
                n_boot=BOOTSTRAP_ITERATIONS,
                seed=RQ1_BOOTSTRAP_SEED,
            )
            rows.append(
                {
                    "analysis_block": "tracer_variance",
                    "grouping": tracer_name,
                    "feature": feature,
                    "effect_name": "framework_eta_squared",
                    "point_estimate": round(eta_squared(values, groups), 4),
                    "ci_lower": round(eta_ci_lower, 4),
                    "ci_upper": round(eta_ci_upper, 4),
                    "bootstrap_iterations": BOOTSTRAP_ITERATIONS,
                }
            )

    baseline = [record for record in select_baseline_records(records) if record.valid_for_action_analysis]
    if baseline:
        for feature in RQ1_FEATURES:
            values = [float(getattr(record, feature)) for record in baseline]
            groups = [record.llm_family for record in baseline]
            eta_ci_lower, eta_ci_upper = bootstrap_ci(
                list(zip(values, groups)),
                lambda sample: eta_squared([item[0] for item in sample], [item[1] for item in sample]),
                n_boot=BOOTSTRAP_ITERATIONS,
                seed=RQ1_BOOTSTRAP_SEED,
            )
            rows.append(
                {
                    "analysis_block": "bash_only_llm_variance",
                    "grouping": "llm_family",
                    "feature": feature,
                    "effect_name": "llm_eta_squared",
                    "point_estimate": round(eta_squared(values, groups), 4),
                    "ci_lower": round(eta_ci_lower, 4),
                    "ci_upper": round(eta_ci_upper, 4),
                    "bootstrap_iterations": BOOTSTRAP_ITERATIONS,
                }
            )
    return rows


def leave_one_framework_out_rows(records: Sequence[ModelRecord]) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    verified = [record for record in records if record.subset == "verified"]
    for tracer_name, rule in TRACER_RULES:
        tracer_records = [record for record in verified if rule(record)]
        frameworks = sorted({record.framework for record in tracer_records})
        if len(frameworks) < 5:
            continue
        for omitted_framework in frameworks:
            reduced = [record for record in tracer_records if record.framework != omitted_framework]
            if len({record.framework for record in reduced}) < 4:
                continue
            eta_values = []
            pairwise_values = []
            for feature in RQ1_FEATURES:
                values = [float(getattr(record, feature)) for record in reduced]
                groups = [record.framework for record in reduced]
                eta_values.append(eta_squared(values, groups))
                pairwise_values.append(_mean_abs_pairwise_difference(values))
            rows.append(
                {
                    "tracer": tracer_name,
                    "omitted_framework": omitted_framework,
                    "frameworks_remaining": len({record.framework for record in reduced}),
                    "median_framework_eta_squared": round(float(np.median(eta_values)), 4),
                    "mean_framework_eta_squared": round(float(np.mean(eta_values)), 4),
                    "median_mean_abs_pair_diff": round(float(np.median(pairwise_values)), 4),
                    "mean_mean_abs_pair_diff": round(float(np.mean(pairwise_values)), 4),
                }
            )
    return rows


def select_baseline_records(records: Sequence[ModelRecord]) -> List[ModelRecord]:
    baseline = [record for record in records if record.subset == "bash-only" and "mini-v1.0.0" in record.model_name.lower()]
    if len(baseline) < 2:
        baseline = [record for record in records if record.subset == "bash-only"]
    return baseline


def llm_variance_rows(records: Sequence[ModelRecord]) -> List[Dict[str, object]]:
    valid = [record for record in select_baseline_records(records) if record.valid_for_action_analysis]
    rows: List[Dict[str, object]] = []
    for feature in RQ1_FEATURES:
        values = [float(getattr(record, feature)) for record in valid]
        groups = [record.llm_family for record in valid]
        rows.append(
            {
                "feature": feature,
                "llm_eta_squared": round(eta_squared(values, groups), 4),
                "llm_kruskal_pvalue": round(kruskal_pvalue(values, groups), 6),
                "design": "bash_only_within_framework",
            }
        )
    return rows


def baseline_rows(records: Sequence[ModelRecord]) -> List[Dict[str, object]]:
    baseline = select_baseline_records(records)
    if not baseline:
        return []
    rows: List[Dict[str, object]] = []
    for feature in ("resolution_rate", "exploration_ratio", "mean_turns", "efficiency_ratio"):
        values = [float(getattr(record, feature)) for record in baseline]
        groups = [record.llm_family for record in baseline]
        rows.append(
            {
                "feature": feature,
                "models": len(baseline),
                "llm_families": len({record.llm_family for record in baseline}),
                "eta_squared": round(eta_squared(values, groups), 4),
                "kruskal_pvalue": round(kruskal_pvalue(values, groups), 6),
                "resolution_rate_min": round(min(record.resolution_rate for record in baseline), 4),
                "resolution_rate_max": round(max(record.resolution_rate for record in baseline), 4),
            }
        )
    return rows


def baseline_by_model_rows(records: Sequence[ModelRecord]) -> List[Dict[str, object]]:
    baseline = select_baseline_records(records)
    if not baseline:
        return []
    rows: List[Dict[str, object]] = []
    for record in sorted(baseline, key=lambda item: (item.llm_family, item.llm_series, item.model_name_normalized, item.model_name)):
        rows.append(
            {
                "subset": record.subset,
                "model_name": record.model_name,
                "model_name_normalized": record.model_name_normalized,
                "llm_family": record.llm_family,
                "llm_series": record.llm_series,
                "resolution_rate": round(record.resolution_rate, 4),
                "mean_turns": round(record.mean_turns, 4),
                "exploration_ratio": round(record.exploration_ratio, 4),
                "efficiency_ratio": round(record.efficiency_ratio, 4),
                "total_trajectories": record.total_trajectories,
                "total_turns": record.total_turns,
            }
        )
    return rows


def factorial_rows(records: Sequence[ModelRecord]) -> List[Dict[str, object]]:
    grouped_records: List[tuple[ModelRecord, str]] = []
    for record in records:
        if record.subset != "verified":
            continue
        llm_group = _factorial_llm_group(record)
        if llm_group is not None:
            grouped_records.append((record, llm_group))

    framework_by_family: Dict[str, set[str]] = defaultdict(set)
    for record, llm_group in grouped_records:
        framework_by_family[record.framework].add(llm_group)
    candidate_frameworks = sorted(framework for framework, families in framework_by_family.items() if len(families) >= 2)
    framework_pairs = []
    for idx, framework_a in enumerate(candidate_frameworks):
        for framework_b in candidate_frameworks[idx + 1 :]:
            framework_pairs.append((framework_a, framework_b))

    rows: List[Dict[str, object]] = []
    for framework_a, framework_b in framework_pairs:
        pair_records = [(record, llm_group) for record, llm_group in grouped_records if record.framework in {framework_a, framework_b}]
        shared_groups = sorted(
            framework_by_family[framework_a].intersection(framework_by_family[framework_b])
        )
        for idx, llm_group_a in enumerate(shared_groups):
            for llm_group_b in shared_groups[idx + 1 :]:
                llm_pair = {llm_group_a, llm_group_b}
                cell_records = [(record, llm_group) for record, llm_group in pair_records if llm_group in llm_pair]
                cells = {(record.framework, llm_group) for record, llm_group in cell_records}
                if len(cells) != 4:
                    continue
                frameworks = [record.framework for record, _ in cell_records]
                llm_groups = [llm_group for _, llm_group in cell_records]
                for feature in RQ1_FEATURES:
                    values = [float(getattr(record, feature)) for record, _ in cell_records]
                    stats_row = two_way_rank_anova(values, frameworks, llm_groups)
                    rows.append(
                        {
                            "framework_a": framework_a,
                            "framework_b": framework_b,
                            "llm_group_a": llm_group_a,
                            "llm_group_b": llm_group_b,
                            "feature": feature,
                            "framework_eta_squared": round(stats_row["eta_squared_a"], 4),
                            "llm_eta_squared": round(stats_row["eta_squared_b"], 4),
                            "interaction_eta_squared": round(stats_row["eta_squared_interaction"], 4),
                            "framework_f": round(stats_row["f_a"], 4),
                            "llm_f": round(stats_row["f_b"], 4),
                            "interaction_f": round(stats_row["f_interaction"], 4),
                            "framework_pvalue": round(stats_row["p_a"], 6),
                            "llm_pvalue": round(stats_row["p_b"], 6),
                            "interaction_pvalue": round(stats_row["p_interaction"], 6),
                            "frameworks": 2,
                            "llm_levels": 2,
                        }
                    )
    return rows


def clustering_payload(records: Sequence[ModelRecord]) -> Dict[str, object]:
    feature_rows = [record.__dict__ for record in records if record.valid_for_action_analysis]
    if not feature_rows:
        return {"summary": [], "assignments": [], "linkage": []}

    clustering = kmeans_with_model_selection(feature_rows, RQ1_FEATURES)
    labels = clustering["labels"]
    assignments = []
    grouped: Dict[int, List[ModelRecord]] = defaultdict(list)
    valid_records = [record for record in records if record.valid_for_action_analysis]

    for record, label in zip(valid_records, labels):
        grouped[int(label)].append(record)
        assignments.append(
            {
                "subset": record.subset,
                "model_name": record.model_name,
                "framework": record.framework,
                "architecture": record.architecture,
                "llm_family": record.llm_family,
                "cluster": int(label),
            }
        )

    summary = []
    for cluster_id, group in sorted(grouped.items()):
        dominant_arch = max({record.architecture for record in group}, key=lambda arch: sum(1 for record in group if record.architecture == arch))
        summary.append(
            {
                "cluster": cluster_id,
                "size": len(group),
                "resolution_rate": round(sum(record.resolved_count for record in group) / max(sum(record.total_trajectories for record in group), 1), 4),
                "dominant_architecture": dominant_arch,
                "frameworks": len({record.framework for record in group}),
                "llm_families": len({record.llm_family for record in group}),
            }
        )

    return {
        "summary": summary,
        "assignments": assignments,
        "linkage": clustering["linkage_rows"],
        "selected_k": clustering["selected_k"],
        "silhouette": clustering["silhouette"],
        "stability_ari": clustering["stability_ari"],
    }


def cfg_tracer_variance_rows(
    records: Sequence[ModelRecord],
    cfg_by_model: Dict[tuple, Dict[str, float]],
) -> List[Dict[str, object]]:
    """For each tracer LLM, compute eta-squared of CFG metrics across frameworks."""
    rows: List[Dict[str, object]] = []
    verified = [r for r in records if r.subset == "verified"]
    for tracer_name, rule in TRACER_RULES:
        tracer_records = [r for r in verified if rule(r)]
        if len(tracer_records) < 5 or len({r.framework for r in tracer_records}) < 5:
            continue
        for metric in CFG_METRICS:
            values: List[float] = []
            groups: List[str] = []
            for r in tracer_records:
                cfg = cfg_by_model.get((r.subset, r.model_name))
                if cfg is None:
                    continue
                values.append(float(cfg.get(metric, 0.0)))
                groups.append(r.framework)
            if len(values) < 3 or len(set(groups)) < 2:
                continue
            rows.append(
                {
                    "tracer": tracer_name,
                    "feature": f"cfg_{metric}",
                    "framework_eta_squared": round(eta_squared(values, groups), 4),
                    "framework_kruskal_pvalue": round(kruskal_pvalue(values, groups), 6),
                }
            )
    return rows


def cfg_llm_variance_rows(
    records: Sequence[ModelRecord],
    cfg_by_model: Dict[tuple, Dict[str, float]],
) -> List[Dict[str, object]]:
    """For bash-only baseline, compute eta-squared of CFG metrics by llm_family."""
    baseline = [r for r in select_baseline_records(records) if r.valid_for_action_analysis]
    rows: List[Dict[str, object]] = []
    for metric in CFG_METRICS:
        values: List[float] = []
        groups: List[str] = []
        for r in baseline:
            cfg = cfg_by_model.get((r.subset, r.model_name))
            if cfg is None:
                continue
            values.append(float(cfg.get(metric, 0.0)))
            groups.append(r.llm_family)
        if len(values) < 3 or len(set(groups)) < 2:
            continue
        rows.append(
            {
                "feature": f"cfg_{metric}",
                "llm_eta_squared": round(eta_squared(values, groups), 4),
                "llm_kruskal_pvalue": round(kruskal_pvalue(values, groups), 6),
                "design": "bash_only_within_framework",
            }
        )
    return rows


def cfg_model_features_rows(
    records: Sequence[ModelRecord],
    cfg_by_model: Dict[tuple, Dict[str, float]],
) -> List[Dict[str, object]]:
    """One row per model with all 6 CFG metric mean values."""
    rows: List[Dict[str, object]] = []
    for r in records:
        cfg = cfg_by_model.get((r.subset, r.model_name))
        if cfg is None:
            continue
        row: Dict[str, object] = {
            "subset": r.subset,
            "model_name": r.model_name,
            "framework": r.framework,
            "architecture": r.architecture,
            "llm_family": r.llm_family,
        }
        for metric in CFG_METRICS:
            row[f"cfg_{metric}"] = round(float(cfg.get(metric, 0.0)), 6)
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# CFG within-framework analysis (non-trivial only)
#
# Cross-framework CFG comparisons (tracer variance, pairwise, paired instances,
# Direction A) were removed because framework design directly determines
# control-flow structure, making such comparisons trivial.
# Only Direction B (within-framework, across LLMs) is retained.
# ---------------------------------------------------------------------------

def cfg_within_framework_rows(
    cfg_data: Dict[tuple, Dict[str, float]],
) -> List[Dict[str, object]]:
    """Direction B: Within bash-only (mini-swe-agent, single framework),
    test whether different LLMs produce different CFG structures.

    Kruskal-Wallis across LLMs at trajectory level (~500 per LLM, 31 LLMs).
    Compare the resulting eta-squared with Direction A to quantify
    framework vs LLM effect on control-flow structure.
    """
    # Collect all bash_single_loop trajectories
    traj_rows: List[Dict[str, object]] = []
    for (s, m, iid), entry in cfg_data.items():
        if entry.get("_architecture") == "bash_single_loop":
            row: Dict[str, object] = {"llm": entry.get("_llm_family", "unknown")}
            for metric in CFG_METRICS:
                row[metric] = float(entry.get(metric, 0.0))
            traj_rows.append(row)

    if len(traj_rows) < 10:
        return []

    rows: List[Dict[str, object]] = []
    n_llms = len({r["llm"] for r in traj_rows})
    for metric in CFG_METRICS:
        values = [r[metric] for r in traj_rows]
        groups = [r["llm"] for r in traj_rows]
        if len(set(groups)) < 2:
            continue
        rows.append(
            {
                "design": "within_framework_across_llms",
                "framework": "mini-swe-agent",
                "architecture": "bash_single_loop",
                "feature": f"cfg_{metric}",
                "n_trajectories": len(values),
                "n_llms": n_llms,
                "eta_squared": round(eta_squared(values, groups), 4),
                "kruskal_pvalue": round(kruskal_pvalue(values, groups), 6),
            }
        )
    return rows


# ---------------------------------------------------------------------------
# Action-feature trajectory-level analyses
# Compute action features directly from the normalized turns.
# ---------------------------------------------------------------------------

ACTION_TRAJ_FEATURES = [
    "exploration_ratio", "modification_ratio", "test_ratio",
    "navigation_ratio", "utility_ratio", "error_rate",
    "cascade_rate", "repetition_rate", "mean_turns",
]


def _load_tracer_action_trajectories(
    parsed_dir: Path,
    records: Sequence[ModelRecord],
) -> Dict[str, List[Dict[str, object]]]:
    """For each tracer, load per-trajectory action features from parsed JSON.

    Returns {tracer_name: [{framework, architecture, instance_id, feature1, ...}, ...]}.
    """
    result: Dict[str, List[Dict[str, object]]] = {}
    for tracer_name, match_fn in TRACER_RULES:
        tracer_records = [r for r in records if match_fn(r)]
        if len({r.framework for r in tracer_records}) < 2:
            continue
        rows: List[Dict[str, object]] = []
        for r in tracer_records:
            model_dir = parsed_dir / r.subset / r.model_name
            if not model_dir.is_dir():
                continue
            for jf in model_dir.glob("*.json"):
                if jf.name.startswith("_"):
                    continue
                try:
                    traj = load_trajectory_file(jf)
                except Exception:
                    continue
                m = compute_trajectory_metrics(traj)
                if m.turns < 1 or m.unknown_turn_ratio > DEFAULT_UNKNOWN_RATE_THRESHOLD:
                    continue
                total = max(sum(m.action_counts.values()), 1)
                row: Dict[str, object] = {
                    "framework": r.framework,
                    "architecture": r.architecture,
                    "instance_id": traj.get("instance_id", jf.stem),
                    "resolved": m.resolved,
                    "exploration_ratio": m.action_counts.get("exploration", 0) / total,
                    "modification_ratio": m.action_counts.get("modification", 0) / total,
                    "test_ratio": m.action_counts.get("test", 0) / total,
                    "navigation_ratio": m.action_counts.get("navigation", 0) / total,
                    "utility_ratio": m.action_counts.get("utility", 0) / total,
                    "error_rate": m.error_rate,
                    "cascade_rate": 1.0 if any(cl >= 3 for cl in m.cascade_lengths) else 0.0,
                    "repetition_rate": m.repetition_rate,
                    "mean_turns": float(m.turns),
                }
                rows.append(row)
        if rows:
            result[tracer_name] = rows
    return result


def action_tracer_trajectory_variance_rows(
    tracer_trajs: Dict[str, List[Dict[str, object]]],
) -> List[Dict[str, object]]:
    """Trajectory-level Kruskal-Wallis for action features across frameworks per tracer."""
    rows: List[Dict[str, object]] = []
    for tracer_name, traj_rows in tracer_trajs.items():
        n_frameworks = len({r["framework"] for r in traj_rows})
        for feat in ACTION_TRAJ_FEATURES:
            values = [float(r[feat]) for r in traj_rows]
            groups = [r["framework"] for r in traj_rows]
            rows.append({
                "tracer": tracer_name,
                "feature": feat,
                "n_trajectories": len(values),
                "n_frameworks": n_frameworks,
                "eta_squared": round(eta_squared(values, groups), 4),
                "kruskal_pvalue": round(kruskal_pvalue(values, groups), 6),
                "level": "trajectory",
            })
    return rows


def action_tracer_pairwise_rows(
    tracer_trajs: Dict[str, List[Dict[str, object]]],
) -> List[Dict[str, object]]:
    """Pairwise Mann-Whitney U on action features at trajectory level per tracer."""
    from scipy.stats import mannwhitneyu

    rows: List[Dict[str, object]] = []
    for tracer_name, traj_rows in tracer_trajs.items():
        by_fw: Dict[str, List[Dict[str, object]]] = defaultdict(list)
        for r in traj_rows:
            by_fw[r["framework"]].append(r)
        for fw_a, fw_b in combinations(sorted(by_fw.keys()), 2):
            for feat in ACTION_TRAJ_FEATURES:
                vals_a = [float(r[feat]) for r in by_fw[fw_a]]
                vals_b = [float(r[feat]) for r in by_fw[fw_b]]
                if len(vals_a) < 5 or len(vals_b) < 5:
                    continue
                try:
                    stat, pvalue = mannwhitneyu(vals_a, vals_b, alternative="two-sided")
                    rank_biserial = 1.0 - (2.0 * stat) / (len(vals_a) * len(vals_b))
                except Exception:
                    pvalue, rank_biserial = 1.0, 0.0
                rows.append({
                    "tracer": tracer_name,
                    "framework_a": fw_a,
                    "framework_b": fw_b,
                    "feature": feat,
                    "n_a": len(vals_a),
                    "n_b": len(vals_b),
                    "rank_biserial": round(rank_biserial, 4),
                    "pvalue": round(pvalue, 6),
                })
    return rows


def action_tracer_paired_instance_rows(
    tracer_trajs: Dict[str, List[Dict[str, object]]],
) -> List[Dict[str, object]]:
    """Paired Wilcoxon on action features: same instance across frameworks."""
    from scipy.stats import wilcoxon

    rows: List[Dict[str, object]] = []
    for tracer_name, traj_rows in tracer_trajs.items():
        by_fw_inst: Dict[str, Dict[str, Dict[str, float]]] = defaultdict(dict)
        for r in traj_rows:
            by_fw_inst[r["framework"]][r["instance_id"]] = {
                f: float(r[f]) for f in ACTION_TRAJ_FEATURES
            }
        for fw_a, fw_b in combinations(sorted(by_fw_inst.keys()), 2):
            shared = set(by_fw_inst[fw_a].keys()) & set(by_fw_inst[fw_b].keys())
            if len(shared) < 10:
                continue
            for feat in ACTION_TRAJ_FEATURES:
                diffs = [by_fw_inst[fw_a][iid].get(feat, 0) - by_fw_inst[fw_b][iid].get(feat, 0)
                         for iid in sorted(shared)]
                nonzero = [d for d in diffs if d != 0.0]
                if len(nonzero) < 10:
                    continue
                try:
                    _, pvalue = wilcoxon(nonzero)
                except Exception:
                    pvalue = 1.0
                rows.append({
                    "tracer": tracer_name,
                    "framework_a": fw_a,
                    "framework_b": fw_b,
                    "feature": feat,
                    "n_paired": len(shared),
                    "n_nonzero": len(nonzero),
                    "mean_diff": round(sum(diffs) / len(diffs), 6),
                    "wilcoxon_pvalue": round(pvalue, 6),
                })
    return rows


def action_within_architecture_rows(
    records: Sequence[ModelRecord],
    tracer_trajs: Dict[str, List[Dict[str, object]]],
) -> List[Dict[str, object]]:
    """Direction A: within same architecture, across frameworks, on action features."""
    rows: List[Dict[str, object]] = []
    for tracer_name, traj_rows in tracer_trajs.items():
        by_arch: Dict[str, List[Dict[str, object]]] = defaultdict(list)
        for r in traj_rows:
            by_arch[r["architecture"]].append(r)
        for arch, arch_rows in sorted(by_arch.items()):
            frameworks = {r["framework"] for r in arch_rows}
            if len(frameworks) < 2:
                continue
            for feat in ACTION_TRAJ_FEATURES:
                values = [float(r[feat]) for r in arch_rows]
                groups = [r["framework"] for r in arch_rows]
                if len(set(groups)) < 2:
                    continue
                rows.append({
                    "tracer": tracer_name,
                    "architecture": arch,
                    "n_frameworks": len(set(groups)),
                    "frameworks": "|".join(sorted(set(groups))),
                    "feature": feat,
                    "n_trajectories": len(values),
                    "eta_squared": round(eta_squared(values, groups), 4),
                    "kruskal_pvalue": round(kruskal_pvalue(values, groups), 6),
                })
    return rows


def action_within_framework_rows(
    parsed_dir: Path,
    records: Sequence[ModelRecord],
) -> List[Dict[str, object]]:
    """Direction B: within mini-swe-agent, across LLMs, on action features."""
    bash_records = [r for r in records if r.architecture == "bash_single_loop"]
    if len({r.llm_family for r in bash_records}) < 2:
        return []

    traj_rows: List[Dict[str, object]] = []
    for r in bash_records:
        model_dir = parsed_dir / r.subset / r.model_name
        if not model_dir.is_dir():
            continue
        for jf in model_dir.glob("*.json"):
            if jf.name.startswith("_"):
                continue
            try:
                traj = load_trajectory_file(jf)
            except Exception:
                continue
            m = compute_trajectory_metrics(traj)
            if m.turns < 1 or m.unknown_turn_ratio > DEFAULT_UNKNOWN_RATE_THRESHOLD:
                continue
            total = max(sum(m.action_counts.values()), 1)
            traj_rows.append({
                "llm": r.llm_family,
                "exploration_ratio": m.action_counts.get("exploration", 0) / total,
                "modification_ratio": m.action_counts.get("modification", 0) / total,
                "test_ratio": m.action_counts.get("test", 0) / total,
                "navigation_ratio": m.action_counts.get("navigation", 0) / total,
                "utility_ratio": m.action_counts.get("utility", 0) / total,
                "error_rate": m.error_rate,
                "cascade_rate": 1.0 if any(cl >= 3 for cl in m.cascade_lengths) else 0.0,
                "repetition_rate": m.repetition_rate,
                "mean_turns": float(m.turns),
            })

    if len(traj_rows) < 10:
        return []

    rows: List[Dict[str, object]] = []
    n_llms = len({r["llm"] for r in traj_rows})
    for feat in ACTION_TRAJ_FEATURES:
        values = [float(r[feat]) for r in traj_rows]
        groups = [r["llm"] for r in traj_rows]
        if len(set(groups)) < 2:
            continue
        rows.append({
            "design": "within_framework_across_llms",
            "framework": "mini-swe-agent",
            "architecture": "bash_single_loop",
            "feature": feat,
            "n_trajectories": len(values),
            "n_llms": n_llms,
            "eta_squared": round(eta_squared(values, groups), 4),
            "kruskal_pvalue": round(kruskal_pvalue(values, groups), 6),
        })
    return rows


def run(parsed_dir: Path, output_dir: Path, subset: str, include_tiers: Sequence[str]) -> Dict[str, object]:
    log("Loading quality tiers and model inventory")
    quality_tiers = load_quality_tiers(output_dir, parsed_dir.parent / "results")
    model_inventory = load_model_inventory(output_dir, parsed_dir.parent / "results")
    inventory_path = resolve_model_inventory_path(output_dir, parsed_dir.parent / "results")
    log("Loading model records")
    records = load_model_records(
        parsed_dir,
        subset=resolve_subset_arg(subset),
        model_metadata=model_inventory,
        cache_dir=output_dir / "auxiliary" / "cache",
        inventory_csv_path=inventory_path,
    )
    records = filter_records(
        records,
        quality_tiers=quality_tiers,
        allowed_tiers=include_tiers,
        require_action_reliable=True,
        exclude_unknown_format=True,
        max_unknown_rate=DEFAULT_UNKNOWN_RATE_THRESHOLD,
    )
    log(f"Loaded {len(records)} filtered model records")

    log("Computing dataset and tracer summaries")
    dataset_rows = dataset_by_architecture(records)
    tracer = tracer_rows(records)
    tracer_variance = tracer_variance_rows(records)
    tracer_pairwise = tracer_pairwise_difference_rows(records)
    effect_size_bootstrap = effect_size_bootstrap_rows(records)
    leave_one_framework_out = leave_one_framework_out_rows(records)
    log("Computing LLM baseline and factorial analyses")
    llm_variance = llm_variance_rows(records)
    baseline = baseline_rows(records)
    baseline_by_model = baseline_by_model_rows(records)
    factorial = factorial_rows(records)
    log("Running clustering")
    clustering = clustering_payload(records)

    payload = {
        "dataset_by_architecture": dataset_rows,
        "tracers": tracer,
        "tracer_variance": tracer_variance,
        "tracer_pairwise_differences": tracer_pairwise,
        "effect_size_bootstrap": effect_size_bootstrap,
        "leave_one_framework_out": leave_one_framework_out,
        "llm_variance": llm_variance,
        "bash_only_baseline": baseline,
        "bash_only_baseline_by_model": baseline_by_model,
        "factorial": factorial,
        "clustering": {
            "selected_k": clustering["selected_k"],
            "silhouette": clustering["silhouette"],
            "stability_ari": clustering["stability_ari"],
            "summary": clustering["summary"],
        },
        "models": records_to_rows(records),
    }

    rq_dir = output_dir / "rq1_drivers"
    log(f"Writing outputs to {rq_dir}")
    write_json(rq_dir / "rq1_drivers.json", payload)
    write_csv(rq_dir / "dataset_by_architecture.csv", dataset_rows)
    write_csv(rq_dir / "tracers.csv", tracer)
    write_csv(rq_dir / "tracer_variance.csv", tracer_variance)
    write_csv(rq_dir / "tracer_pairwise_differences.csv", tracer_pairwise)
    write_csv(rq_dir / "effect_size_bootstrap.csv", effect_size_bootstrap)
    write_csv(rq_dir / "sensitivity_leave_one_framework_out.csv", leave_one_framework_out)
    write_csv(rq_dir / "llm_variance.csv", llm_variance)
    write_csv(rq_dir / "factorial.csv", factorial)
    if baseline:
        write_csv(rq_dir / "bash_only_baseline.csv", baseline)
    if baseline_by_model:
        write_csv(rq_dir / "bash_only_baseline_by_model.csv", baseline_by_model)
    write_csv(rq_dir / "archetypes.csv", clustering["summary"])
    write_csv(rq_dir / "cluster_assignments.csv", clustering["assignments"])
    write_csv(rq_dir / "hierarchical_linkage.csv", clustering["linkage"])
    write_csv(rq_dir / "model_features.csv", records_to_rows(records))

    # --- CFG integration (additive only) ---
    cfg_data = load_cfg_metrics(output_dir, parsed_dir.parent / "results")
    if cfg_data:
        log("Computing CFG variance decomposition")
        cfg_by_model = aggregate_cfg_by_model(cfg_data)
        cfg_llm_var = cfg_llm_variance_rows(records, cfg_by_model)
        cfg_model_feat = cfg_model_features_rows(records, cfg_by_model)
        payload["cfg_llm_variance"] = cfg_llm_var
        payload["cfg_model_features"] = cfg_model_feat
        if cfg_llm_var:
            write_csv(rq_dir / "cfg_llm_variance.csv", cfg_llm_var)
        if cfg_model_feat:
            write_csv(rq_dir / "cfg_model_features.csv", cfg_model_feat)
        log(f"CFG integration: {len(cfg_llm_var)} LLM rows, {len(cfg_model_feat)} model rows")

        # NOTE: CFG tracer variance, pairwise, paired instances, and Direction A
        # were removed because they are trivial — framework design directly
        # determines CFG structure, so "framework affects CFG" is not a finding.
        # Only Direction B (within-framework, across LLMs) is non-trivial.
        log("Computing CFG within-framework (Dir B only — non-trivial)")
        cfg_within_fw = cfg_within_framework_rows(cfg_data)
        payload["cfg_within_framework"] = cfg_within_fw
        if cfg_within_fw:
            write_csv(rq_dir / "cfg_within_framework.csv", cfg_within_fw)
        log(f"CFG Dir B: {len(cfg_within_fw)} rows")
    else:
        log("CFG data not found, skipping CFG variance analysis")

    # --- Action-feature trajectory-level analyses (no CFG circularity) ---
    log("Loading tracer action trajectories from parsed data")
    action_tracer_trajs = _load_tracer_action_trajectories(parsed_dir, records)
    if action_tracer_trajs:
        total_trajs = sum(len(v) for v in action_tracer_trajs.values())
        log(f"Loaded {total_trajs} tracer action trajectories across {len(action_tracer_trajs)} tracers")

        act_traj_var = action_tracer_trajectory_variance_rows(action_tracer_trajs)
        act_traj_pw = action_tracer_pairwise_rows(action_tracer_trajs)
        act_traj_paired = action_tracer_paired_instance_rows(action_tracer_trajs)
        act_within_arch = action_within_architecture_rows(records, action_tracer_trajs)
        act_within_fw = action_within_framework_rows(parsed_dir, records)

        payload["action_tracer_trajectory_variance"] = act_traj_var
        payload["action_tracer_pairwise"] = act_traj_pw
        payload["action_tracer_paired_instances"] = act_traj_paired
        payload["action_within_architecture"] = act_within_arch
        payload["action_within_framework"] = act_within_fw

        if act_traj_var:
            write_csv(rq_dir / "action_tracer_trajectory_variance.csv", act_traj_var)
        if act_traj_pw:
            write_csv(rq_dir / "action_tracer_pairwise.csv", act_traj_pw)
        if act_traj_paired:
            write_csv(rq_dir / "action_tracer_paired_instances.csv", act_traj_paired)
        if act_within_arch:
            write_csv(rq_dir / "action_within_architecture.csv", act_within_arch)
        if act_within_fw:
            write_csv(rq_dir / "action_within_framework.csv", act_within_fw)

        log(f"Action trajectory-level: {len(act_traj_var)} variance, {len(act_traj_pw)} pairwise, {len(act_traj_paired)} paired, Dir A {len(act_within_arch)}, Dir B {len(act_within_fw)}")
    else:
        log("No tracer action trajectories loaded, skipping action trajectory-level analysis")

    log("Finished")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="RQ1: framework design vs. LLM capability")
    parser.add_argument("--parsed-dir", default="parsed_trajectories", help="Path to parsed trajectories")
    parser.add_argument("--output-dir", default="results", help="Directory for RQ outputs")
    parser.add_argument("--subset", default="both", help="bash-only, verified, or both")
    parser.add_argument(
        "--tiers",
        default="core,usable_with_caveats",
        help="Comma-separated research-ready tiers to include if research_ready_data_list.csv exists",
    )
    args = parser.parse_args()

    payload = run(
        parsed_dir=Path(args.parsed_dir),
        output_dir=Path(args.output_dir),
        subset=args.subset,
        include_tiers=[tier.strip() for tier in args.tiers.split(",") if tier.strip()],
    )
    print("RQ1 complete")
    print(f"Architectures: {len(payload['dataset_by_architecture'])}")
    print(f"Tracers: {len(payload['tracers'])}")
    print(f"Models analyzed: {len(payload['models'])}")


if __name__ == "__main__":
    main()

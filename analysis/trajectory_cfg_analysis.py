#!/usr/bin/env python3
"""Trajectory control-flow graph analysis using Level-C rule-based motifs."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
import sys
from typing import Dict, Iterable, List, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis.rq.common import (
    DEFAULT_UNKNOWN_RATE_THRESHOLD,
    ModelMetadata,
    compute_trajectory_metrics,
    infer_architecture,
    is_error_observation,
    iter_parsed_model_dirs,
    load_model_inventory,
    load_trajectory_file,
    resolve_subset_arg,
    safe_mean,
    shannon_entropy,
    write_csv,
    write_json,
)


def log(message: str) -> None:
    print(f"[CFG] {message}", flush=True)


GRAPH_VARIANTS = (
    ("single_state_with_stage", 1, True),
    ("single_state_no_stage", 1, False),
    ("motif_2_with_stage", 2, True),
    ("motif_2_no_stage", 2, False),
)


def stage_context(turn_idx: int, n_turns: int) -> str:
    if n_turns <= 1:
        return "early"
    frac = turn_idx / n_turns
    if frac < (1.0 / 3.0):
        return "early"
    if frac < (2.0 / 3.0):
        return "mid"
    return "late"


def contextual_state(turns: Sequence[dict], turn_idx: int, include_stage: bool = True) -> str:
    turn = turns[turn_idx]
    action_type = str(turn.get("action_type", "") or "unknown").strip().lower() or "unknown"
    if action_type not in {"exploration", "modification", "test", "navigation", "utility", "unknown"}:
        action_type = "unknown"
    error_context = "pre_error"
    if turn_idx > 0 and is_error_observation(str(turns[turn_idx - 1].get("observation", "") or "")):
        error_context = "post_error"
    if include_stage:
        return f"{action_type}__{error_context}__{stage_context(turn_idx, len(turns))}"
    return f"{action_type}__{error_context}"


def level_b_states(turns: Sequence[dict], include_stage: bool = True) -> List[str]:
    return [contextual_state(turns, idx, include_stage=include_stage) for idx in range(len(turns))]


def level_c_motifs(states: Sequence[str], motif_len: int = 2) -> List[str]:
    if len(states) < motif_len:
        return []
    motifs = []
    for start in range(len(states) - motif_len + 1):
        motifs.append(" -> ".join(states[start : start + motif_len]))
    return motifs


def motif_edges(motifs: Sequence[str]) -> List[Tuple[str, str]]:
    if len(motifs) < 2:
        return []
    return [(motifs[idx], motifs[idx + 1]) for idx in range(len(motifs) - 1)]


def backtrack_rate(sequence: Sequence[str]) -> float:
    if len(sequence) < 3:
        return 0.0
    backtracks = sum(1 for idx in range(2, len(sequence)) if sequence[idx] == sequence[idx - 2])
    return backtracks / (len(sequence) - 2)


def summarize_cfg(
    states: Sequence[str],
    motifs: Sequence[str],
    edges: Sequence[Tuple[str, str]],
) -> Dict[str, float]:
    motif_counts = Counter(motifs)
    edge_counts = Counter(edges)
    motif_total = len(motifs)
    edge_total = len(edges)
    revisits = max(motif_total - len(motif_counts), 0)
    post_error_motifs = sum(1 for motif in motifs if "__post_error" in motif)
    return {
        "state_count": len(states),
        "motif_count": motif_total,
        "edge_count": edge_total,
        "unique_state_count": len(set(states)),
        "unique_motif_count": len(motif_counts),
        "unique_edge_count": len(edge_counts),
        "motif_entropy": shannon_entropy(list(motifs)),
        "transition_entropy": shannon_entropy([f"{src}=>{dst}" for src, dst in edges]),
        "self_loop_rate": (sum(1 for src, dst in edges if src == dst) / edge_total) if edge_total else 0.0,
        "revisit_rate": (revisits / motif_total) if motif_total else 0.0,
        "backtrack_rate": backtrack_rate(motifs),
        "post_error_motif_ratio": (post_error_motifs / motif_total) if motif_total else 0.0,
    }


def build_graph_variant(turns: Sequence[dict], motif_len: int, include_stage: bool) -> Dict[str, object]:
    states = level_b_states(turns, include_stage=include_stage)
    motifs = level_c_motifs(states, motif_len=motif_len)
    if not motifs:
        return {
            "states": states,
            "nodes": [],
            "edges": [],
            "summary": summarize_cfg(states, [], []),
        }
    edges = motif_edges(motifs)
    summary = summarize_cfg(states, motifs, edges)
    return {
        "states": states,
        "nodes": motifs,
        "edges": edges,
        "summary": summary,
    }


def aggregate_rows(rows: Sequence[Dict[str, object]], group_field: str) -> List[Dict[str, object]]:
    groups: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for row in rows:
        groups[str(row[group_field])].append(row)
    summary: List[Dict[str, object]] = []
    metric_fields = [
        "turns",
        "state_count",
        "motif_count",
        "edge_count",
        "unique_state_count",
        "unique_motif_count",
        "unique_edge_count",
        "motif_entropy",
        "transition_entropy",
        "self_loop_rate",
        "revisit_rate",
        "backtrack_rate",
        "post_error_motif_ratio",
        "error_rate",
        "cascade_rate",
        "repetition_rate",
        "resolution",
    ]
    for group_value, items in sorted(groups.items()):
        row: Dict[str, object] = {
            group_field: group_value,
            "trajectories": len(items),
            "models": len({(str(item["subset"]), str(item["model_name"])) for item in items}),
        }
        for field in metric_fields:
            row[field] = round(safe_mean([float(item[field]) for item in items]), 4)
        summary.append(row)
    return summary


def frequency_rows(counter_by_group: Dict[str, Counter], label_name: str) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for group, counter in sorted(counter_by_group.items()):
        total = sum(counter.values())
        for label, count in counter.most_common():
            rows.append(
                {
                    "group": group,
                    label_name: label,
                    "count": count,
                    "proportion": round(count / max(total, 1), 6),
                }
            )
    return rows


def _process_single_model(args: Tuple) -> Tuple[List[Dict[str, object]], Dict[str, int]]:
    """Process one model directory: load trajectories, build CFG, return rows.

    Designed to be called by multiprocessing.Pool.map().
    """
    subset_name, model_dir_str, metadata_dict, unknown_threshold = args
    model_dir = Path(model_dir_str)
    metadata = ModelMetadata(**metadata_dict)
    framework = metadata.framework
    architecture = infer_architecture(subset_name, framework, metadata.format_type)

    rows: List[Dict[str, object]] = []
    stats: Dict[str, int] = Counter()

    traj_files = sorted(p for p in model_dir.glob("*.json") if p.name != "_summary.json")
    stats["trajectory_files_seen"] = len(traj_files)

    for traj_path in traj_files:
        traj = load_trajectory_file(traj_path)
        turns = list(traj.get("turns", []) or [])
        if len(turns) < 2:
            stats["short_trajectories_skipped"] = stats.get("short_trajectories_skipped", 0) + 1
            continue
        metrics = compute_trajectory_metrics(traj)
        if metrics.unknown_turn_ratio > unknown_threshold:
            stats["high_unknown_trajectories_skipped"] = stats.get("high_unknown_trajectories_skipped", 0) + 1
            continue
        variant_payload = {
            variant_name: build_graph_variant(turns, motif_len=motif_len, include_stage=include_stage)
            for variant_name, motif_len, include_stage in GRAPH_VARIANTS
        }
        main_variant = variant_payload["motif_2_with_stage"]
        motifs = list(main_variant["nodes"])
        if not motifs:
            stats["no_motif_trajectories_skipped"] = stats.get("no_motif_trajectories_skipped", 0) + 1
            continue
        cfg = dict(main_variant["summary"])
        rows.append(
            {
                "subset": subset_name,
                "model_name": model_dir.name,
                "model_name_normalized": metadata.model_name_normalized,
                "framework": framework,
                "architecture": architecture,
                "llm_family": metadata.llm_family,
                "llm_series": metadata.llm_series,
                "format_type": metadata.format_type,
                "instance_id": str(traj.get("instance_id", "") or traj_path.stem),
                "resolved": bool(traj.get("resolved", False)),
                "resolution_bucket": "resolved" if bool(traj.get("resolved", False)) else "unresolved",
                "resolution": 1.0 if bool(traj.get("resolved", False)) else 0.0,
                "turns": len(turns),
                "error_rate": round(metrics.error_rate, 6),
                "cascade_rate": 1.0 if any(length >= 3 for length in metrics.cascade_lengths) else 0.0,
                "repetition_rate": round(metrics.repetition_rate, 6),
                "state_count": cfg["state_count"],
                "motif_count": cfg["motif_count"],
                "edge_count": cfg["edge_count"],
                "unique_state_count": cfg["unique_state_count"],
                "unique_motif_count": cfg["unique_motif_count"],
                "unique_edge_count": cfg["unique_edge_count"],
                "motif_entropy": round(cfg["motif_entropy"], 6),
                "transition_entropy": round(cfg["transition_entropy"], 6),
                "self_loop_rate": round(cfg["self_loop_rate"], 6),
                "revisit_rate": round(cfg["revisit_rate"], 6),
                "backtrack_rate": round(cfg["backtrack_rate"], 6),
                "post_error_motif_ratio": round(cfg["post_error_motif_ratio"], 6),
                "level_b_states": list(main_variant["states"]),
                "level_c_motifs": motifs,
                "motif_edges": list(main_variant["edges"]),
                "cfg_variants": {
                    variant_name: {
                        "node_count": int(payload["summary"]["motif_count"]),
                        "unique_node_count": int(payload["summary"]["unique_motif_count"]),
                        "edge_count": int(payload["summary"]["edge_count"]),
                        "motif_entropy": float(payload["summary"]["motif_entropy"]),
                        "transition_entropy": float(payload["summary"]["transition_entropy"]),
                        "self_loop_rate": float(payload["summary"]["self_loop_rate"]),
                        "revisit_rate": float(payload["summary"]["revisit_rate"]),
                        "backtrack_rate": float(payload["summary"]["backtrack_rate"]),
                        "post_error_motif_ratio": float(payload["summary"]["post_error_motif_ratio"]),
                    }
                        for variant_name, payload in variant_payload.items()
                    },
                }
            )
        stats["trajectories_included"] = stats.get("trajectories_included", 0) + 1
    return rows, dict(stats)


def load_filtered_trajectory_rows(
    parsed_dir: Path,
    subset: str | None,
    inventory: Dict[Tuple[str, str], ModelMetadata],
    unknown_threshold: float,
) -> Tuple[List[Dict[str, object]], Dict[str, int]]:
    """Load and process all trajectories, building CFG for each.

    Uses multiprocessing to parallelize across models.
    """
    import multiprocessing
    import os

    model_dirs = list(iter_parsed_model_dirs(parsed_dir, subset=subset))
    total_models = len(model_dirs)

    # Build args for each model
    tasks = []
    stats = Counter()
    for subset_name, model_dir in model_dirs:
        metadata = inventory.get((subset_name, model_dir.name))
        if metadata is None:
            stats["missing_metadata_models"] += 1
            continue
        if not metadata.format_type or metadata.format_type == "unknown":
            stats["unknown_format_models"] += 1
            continue
        # Serialize ModelMetadata fields + extra for pickling
        metadata_dict = {
            "framework": metadata.framework,
            "llm_family": metadata.llm_family,
            "llm_series": metadata.llm_series,
            "model_name_normalized": metadata.model_name_normalized,
            "format_type": metadata.format_type,
        }
        tasks.append((subset_name, str(model_dir), metadata_dict, unknown_threshold))

    n_workers = min(len(tasks), max(1, os.cpu_count() or 1))
    log(f"Processing {len(tasks)} models with {n_workers} workers")

    all_rows: List[Dict[str, object]] = []

    if n_workers > 1 and len(tasks) > 2:
        with multiprocessing.Pool(n_workers) as pool:
            for i, (model_rows, model_stats) in enumerate(
                pool.imap_unordered(_process_single_model, tasks), start=1
            ):
                all_rows.extend(model_rows)
                for k, v in model_stats.items():
                    stats[k] += v
                stats["models_seen"] += 1
                if i == 1 or i % 10 == 0 or i == len(tasks):
                    log(f"Completed {i}/{len(tasks)} models ({len(all_rows)} trajectories so far)")
    else:
        for i, task in enumerate(tasks, start=1):
            model_rows, model_stats = _process_single_model(task)
            all_rows.extend(model_rows)
            for k, v in model_stats.items():
                stats[k] += v
            stats["models_seen"] += 1
            if i == 1 or i % 10 == 0 or i == len(tasks):
                log(f"Scanning model {i}/{len(tasks)}")

    return all_rows, dict(stats)


def sensitivity_rows(rows: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    output: List[Dict[str, object]] = []
    metric_fields = [
        "node_count",
        "unique_node_count",
        "edge_count",
        "motif_entropy",
        "transition_entropy",
        "self_loop_rate",
        "revisit_rate",
        "backtrack_rate",
        "post_error_motif_ratio",
    ]
    for variant_name, _, _ in GRAPH_VARIANTS:
        variant_rows = [row["cfg_variants"][variant_name] for row in rows]
        output.append(
            {
                "variant": variant_name,
                "trajectories": len(variant_rows),
                **{
                    f"mean_{field}": round(safe_mean([float(item[field]) for item in variant_rows]), 6)
                    for field in metric_fields
                },
            }
        )
    return output


def sensitivity_group_rows(rows: Sequence[Dict[str, object]], group_field: str) -> List[Dict[str, object]]:
    out: List[Dict[str, object]] = []
    groups: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for row in rows:
        groups[str(row[group_field])].append(row)
    for group_value, items in sorted(groups.items()):
        for variant_name, _, _ in GRAPH_VARIANTS:
            variant_rows = [item["cfg_variants"][variant_name] for item in items]
            out.append(
                {
                    "group_field": group_field,
                    "group_value": group_value,
                    "variant": variant_name,
                    "trajectories": len(variant_rows),
                    "mean_transition_entropy": round(safe_mean([float(item["transition_entropy"]) for item in variant_rows]), 6),
                    "mean_self_loop_rate": round(safe_mean([float(item["self_loop_rate"]) for item in variant_rows]), 6),
                    "mean_revisit_rate": round(safe_mean([float(item["revisit_rate"]) for item in variant_rows]), 6),
                    "mean_backtrack_rate": round(safe_mean([float(item["backtrack_rate"]) for item in variant_rows]), 6),
                    "mean_post_error_motif_ratio": round(safe_mean([float(item["post_error_motif_ratio"]) for item in variant_rows]), 6),
                }
            )
    return out


def run(parsed_dir: Path, output_dir: Path, subset: str, unknown_threshold: float) -> Dict[str, object]:
    model_inventory = load_model_inventory(output_dir, parsed_dir.parent / "results")
    trajectory_rows, stats = load_filtered_trajectory_rows(
        parsed_dir=parsed_dir,
        subset=resolve_subset_arg(subset),
        inventory=model_inventory,
        unknown_threshold=unknown_threshold,
    )

    log(f"Included {len(trajectory_rows)} trajectories after filtering")

    architecture_summary = aggregate_rows(trajectory_rows, "architecture")
    framework_summary = aggregate_rows(trajectory_rows, "framework")
    resolution_summary = aggregate_rows(
        [{**row, "resolution_bucket": "resolved" if row["resolved"] else "unresolved"} for row in trajectory_rows],
        "resolution_bucket",
    )
    subset_summary = aggregate_rows(trajectory_rows, "subset")
    cascade_summary = aggregate_rows(
        [{**row, "cascade_bucket": "cascade" if row["cascade_rate"] else "non_cascade"} for row in trajectory_rows],
        "cascade_bucket",
    )

    motif_inventory_counter: Counter = Counter()
    motif_node_by_architecture: Dict[str, Counter] = defaultdict(Counter)
    motif_edge_by_architecture: Dict[str, Counter] = defaultdict(Counter)

    for row in trajectory_rows:
        architecture = str(row["architecture"])
        motifs = list(row["level_c_motifs"])
        edges = list(row["motif_edges"])
        motif_inventory_counter.update(motifs)
        motif_node_by_architecture[architecture].update(motifs)
        motif_edge_by_architecture[architecture].update([f"{src} => {dst}" for src, dst in edges])

    motif_inventory = [
        {
            "motif": motif,
            "count": count,
            "proportion": round(count / max(sum(motif_inventory_counter.values()), 1), 6),
        }
        for motif, count in motif_inventory_counter.most_common()
    ]
    motif_node_frequencies = frequency_rows(motif_node_by_architecture, "motif")
    motif_edge_frequencies = frequency_rows(motif_edge_by_architecture, "edge")
    graph_sensitivity = sensitivity_rows(trajectory_rows)
    graph_sensitivity_groups = (
        sensitivity_group_rows(trajectory_rows, "architecture")
        + sensitivity_group_rows(trajectory_rows, "resolution_bucket")
        + sensitivity_group_rows(
            [{**row, "cascade_bucket": "cascade" if row["cascade_rate"] else "non_cascade"} for row in trajectory_rows],
            "cascade_bucket",
        )
    )

    summary = {
        "subset": subset,
        "unknown_threshold": unknown_threshold,
        "included_trajectories": len(trajectory_rows),
        "included_models": len({(row["subset"], row["model_name"]) for row in trajectory_rows}),
        "architectures": sorted({str(row["architecture"]) for row in trajectory_rows}),
        "frameworks": len({str(row["framework"]) for row in trajectory_rows}),
        "top_motifs": motif_inventory[:20],
        "graph_definition_sensitivity": graph_sensitivity,
        "stats": stats,
    }

    cfg_dir = output_dir / "trajectory_cfg"
    log(f"Writing outputs to {cfg_dir}")
    write_json(cfg_dir / "trajectory_cfg_summary.json", summary)
    write_csv(
        cfg_dir / "trajectory_cfg_metrics.csv",
        [
            {
                key: value
                for key, value in row.items()
                if key not in {"level_b_states", "level_c_motifs", "motif_edges", "cfg_variants"}
            }
            for row in trajectory_rows
        ],
    )
    write_csv(cfg_dir / "subset_cfg_summary.csv", subset_summary)
    write_csv(cfg_dir / "architecture_cfg_summary.csv", architecture_summary)
    write_csv(cfg_dir / "framework_cfg_summary.csv", framework_summary)
    write_csv(cfg_dir / "resolution_cfg_summary.csv", resolution_summary)
    write_csv(cfg_dir / "cascade_cfg_summary.csv", cascade_summary)
    write_csv(cfg_dir / "motif_inventory.csv", motif_inventory)
    write_csv(cfg_dir / "motif_node_frequencies.csv", motif_node_frequencies)
    write_csv(cfg_dir / "motif_edge_frequencies.csv", motif_edge_frequencies)
    write_csv(cfg_dir / "graph_definition_sensitivity.csv", graph_sensitivity_groups)
    write_json(cfg_dir / "graph_definition_sensitivity_summary.json", graph_sensitivity)

    # Motif distribution clustering: data-driven architecture validation
    log("Running motif distribution clustering")
    clustering_result = motif_distribution_clustering(trajectory_rows)
    if clustering_result.get("status") == "ok":
        write_json(cfg_dir / "motif_clustering_summary.json", {
            k: v for k, v in clustering_result.items() if k != "assignments"
        })
        write_csv(cfg_dir / "motif_clustering_assignments.csv", clustering_result["assignments"])
        write_csv(cfg_dir / "motif_clustering_profiles.csv", clustering_result["cluster_profiles"])
        write_csv(cfg_dir / "motif_clustering_crosstab.csv", clustering_result["crosstab"])
        log(f"Motif clustering: K={clustering_result['best_k']}, "
            f"silhouette={clustering_result['best_silhouette']}, "
            f"ARI vs format-based={clustering_result['best_ari_vs_format']}")
        summary["motif_clustering"] = {
            "best_k": clustering_result["best_k"],
            "best_silhouette": clustering_result["best_silhouette"],
            "ari_vs_format": clustering_result["best_ari_vs_format"],
        }
    else:
        log(f"Motif clustering skipped: {clustering_result.get('reason', 'unknown')}")

    return summary


# ---------------------------------------------------------------------------
# Motif Distribution Clustering: data-driven architecture validation
# ---------------------------------------------------------------------------

def motif_distribution_clustering(
    trajectory_rows: Sequence[Dict[str, object]],
) -> Dict[str, object]:
    """Cluster models by their motif frequency distribution.

    Each model's characteristic control-flow vocabulary (which motifs appear
    and how often) defines its position in motif space. Hierarchical clustering
    on these distributions produces data-driven architecture groups that can
    be compared with the format-based taxonomy.

    Returns dict with clustering results, including ARI against format-based
    architecture labels.
    """
    from sklearn.cluster import AgglomerativeClustering
    from sklearn.metrics import adjusted_rand_score, silhouette_score
    from sklearn.preprocessing import normalize

    # Step 1: Build per-model motif frequency vectors
    model_motifs: Dict[str, Counter] = defaultdict(Counter)
    model_meta: Dict[str, Dict[str, str]] = {}

    for row in trajectory_rows:
        key = f"{row['subset']}|{row['model_name']}"
        motifs = list(row.get("level_c_motifs", []))
        model_motifs[key].update(motifs)
        if key not in model_meta:
            model_meta[key] = {
                "subset": str(row["subset"]),
                "model_name": str(row["model_name"]),
                "framework": str(row["framework"]),
                "architecture": str(row["architecture"]),
                "llm_family": str(row.get("llm_family", "")),
            }

    if len(model_motifs) < 5:
        log("Too few models for motif clustering")
        return {"status": "skipped", "reason": "too_few_models"}

    # Step 2: Build vocabulary and feature matrix
    all_motifs_counter: Counter = Counter()
    for mc in model_motifs.values():
        all_motifs_counter.update(mc.keys())

    # Keep motifs appearing in at least 2 models
    vocab = sorted(m for m, c in all_motifs_counter.items() if c >= 2)
    if len(vocab) < 5:
        log("Too few shared motifs for clustering")
        return {"status": "skipped", "reason": "too_few_motifs"}

    model_keys = sorted(model_motifs.keys())
    n_models = len(model_keys)

    # Build matrix: rows = models, columns = motif proportions
    import numpy as np
    matrix = np.zeros((n_models, len(vocab)))
    for i, key in enumerate(model_keys):
        mc = model_motifs[key]
        total = max(sum(mc.values()), 1)
        for j, motif in enumerate(vocab):
            matrix[i, j] = mc.get(motif, 0) / total

    # L1 normalize (each row sums to 1)
    matrix = normalize(matrix, norm="l1", axis=1)

    # Step 3: Hierarchical clustering, try K=3..8
    format_labels = [model_meta[k]["architecture"] for k in model_keys]
    best_k = 5
    best_sil = -1.0
    results_by_k: Dict[int, Dict[str, object]] = {}

    for k in range(3, 9):
        clustering = AgglomerativeClustering(n_clusters=k, linkage="ward")
        labels = clustering.fit_predict(matrix)
        sil = float(silhouette_score(matrix, labels)) if len(set(labels)) > 1 else -1.0
        ari = float(adjusted_rand_score(format_labels, labels))
        results_by_k[k] = {
            "k": k,
            "silhouette": round(sil, 4),
            "ari_vs_format": round(ari, 4),
            "labels": labels.tolist(),
        }
        if sil > best_sil:
            best_sil = sil
            best_k = k

    # Step 4: Build per-model assignment table for best K
    best_labels = results_by_k[best_k]["labels"]
    assignment_rows: List[Dict[str, object]] = []
    for i, key in enumerate(model_keys):
        meta = model_meta[key]
        assignment_rows.append({
            "subset": meta["subset"],
            "model_name": meta["model_name"],
            "framework": meta["framework"],
            "format_architecture": meta["architecture"],
            "llm_family": meta["llm_family"],
            "motif_cluster": int(best_labels[i]),
        })

    # Step 5: Cluster characterization — top motifs per cluster
    cluster_profiles: List[Dict[str, object]] = []
    for cluster_id in range(best_k):
        cluster_indices = [i for i, l in enumerate(best_labels) if l == cluster_id]
        if not cluster_indices:
            continue
        cluster_mean = matrix[cluster_indices].mean(axis=0)
        top_motif_indices = cluster_mean.argsort()[-5:][::-1]
        top_motifs = [(vocab[j], round(float(cluster_mean[j]), 4)) for j in top_motif_indices]

        # Architecture composition
        arch_counts: Counter = Counter(format_labels[i] for i in cluster_indices)

        cluster_profiles.append({
            "cluster": cluster_id,
            "size": len(cluster_indices),
            "top_motifs": "; ".join(f"{m}({p})" for m, p in top_motifs),
            "architecture_composition": "; ".join(f"{a}:{c}" for a, c in arch_counts.most_common()),
            "dominant_architecture": arch_counts.most_common(1)[0][0],
        })

    # Step 6: Cross-tabulation
    crosstab_rows: List[Dict[str, object]] = []
    arch_set = sorted(set(format_labels))
    for cluster_id in range(best_k):
        row: Dict[str, object] = {"motif_cluster": cluster_id}
        for arch in arch_set:
            row[arch] = sum(1 for i, l in enumerate(best_labels)
                           if l == cluster_id and format_labels[i] == arch)
        crosstab_rows.append(row)

    return {
        "status": "ok",
        "n_models": n_models,
        "n_motifs_in_vocab": len(vocab),
        "best_k": best_k,
        "best_silhouette": round(best_sil, 4),
        "best_ari_vs_format": round(results_by_k[best_k]["ari_vs_format"], 4),
        "k_scan": [
            {"k": v["k"], "silhouette": v["silhouette"], "ari_vs_format": v["ari_vs_format"]}
            for v in results_by_k.values()
        ],
        "assignments": assignment_rows,
        "cluster_profiles": cluster_profiles,
        "crosstab": crosstab_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Trajectory CFG analysis with Level-C rule-based motifs")
    parser.add_argument("--parsed-dir", default="parsed_trajectories", help="Path to parsed trajectories")
    parser.add_argument("--output-dir", default="results", help="Directory for analysis outputs")
    parser.add_argument("--subset", default="both", help="bash-only, verified, or both")
    parser.add_argument(
        "--unknown-threshold",
        type=float,
        default=DEFAULT_UNKNOWN_RATE_THRESHOLD,
        help="Exclude trajectories with unknown_turn_ratio above this threshold",
    )
    args = parser.parse_args()

    summary = run(
        parsed_dir=Path(args.parsed_dir),
        output_dir=Path(args.output_dir),
        subset=args.subset,
        unknown_threshold=args.unknown_threshold,
    )
    print("Trajectory CFG analysis complete")
    print(f"Included trajectories: {summary['included_trajectories']}")
    print(f"Included models: {summary['included_models']}")
    print(f"Architectures: {len(summary['architectures'])}")


if __name__ == "__main__":
    main()

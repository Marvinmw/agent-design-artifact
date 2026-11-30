#!/usr/bin/env python3
"""Data-driven interaction protocol taxonomy from trace properties.

Classifies agent models into protocol types using PCA on 14 behavioral
features followed by k-means clustering.

Pipeline:
  1. Load model records via common.py (same features used by RQ1-RQ3)
  2. Extract 14 behavioral features per model from ModelRecord
  3. z-score normalize all features
  4. PCA dimensionality reduction (default: 3 components, ~61% variance)
  5. k-means clustering (default: k=5)
  6. Output: taxonomy_mapping.csv, taxonomy_thresholds.json, taxonomy_trace_features.csv

IMPORTANT: Features are computed by common.py's load_model_record() →
compute_trajectory_metrics(), ensuring consistency with RQ analyses.
This script does NOT recompute features from raw trajectories.

Usage:
    python taxonomy_from_traces.py --parsed-dir parsed_trajectories --output-dir results
    python taxonomy_from_traces.py --parsed-dir parsed_trajectories --output-dir results --k 4
"""

import argparse
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

# Add parent to path for common imports
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    ModelRecord,
    iter_parsed_model_dirs,
    load_model_record,
    load_model_inventory,
    filter_records,
)


# The 14 behavioral features come from the shared ModelRecord.
FEATURE_NAMES = [
    "log_median_turns",       # log1p(mean_turns) — proxy for median
    "exploration_ratio",
    "modification_ratio",
    "test_ratio",
    "navigation_ratio",
    "error_rate",
    "cascade_rate",
    "recovery_rate",
    "repetition_rate",
    "first_modification_timing",
    "transition_point",
    "late_stage_entropy",
    "efficiency_ratio",
    "mean_cascade_length",
]


def model_record_to_features(record: ModelRecord) -> Dict[str, float]:
    """Extract the 14 clustering features from a ModelRecord.

    Uses the exact same computed values as RQ analyses to ensure consistency.
    """
    return {
        "log_median_turns": math.log1p(record.mean_turns),
        "exploration_ratio": record.exploration_ratio,
        "modification_ratio": record.modification_ratio,
        "test_ratio": record.test_ratio,
        "navigation_ratio": record.navigation_ratio,
        "error_rate": record.error_rate,
        "cascade_rate": record.cascade_rate,
        "recovery_rate": record.recovery_rate,
        "repetition_rate": record.repetition_rate,
        "first_modification_timing": record.first_modification_timing,
        "transition_point": record.transition_point,
        "late_stage_entropy": record.late_stage_entropy,
        "efficiency_ratio": record.efficiency_ratio,
        "mean_cascade_length": record.mean_cascade_length,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Data-driven taxonomy: PCA on 14 features + k-means"
    )
    parser.add_argument("--parsed-dir", default="parsed_trajectories")
    parser.add_argument("--inventory", default="results/metadata/model_inventory.csv")
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--k", type=int, default=5, help="Number of clusters (default: 5)")
    parser.add_argument("--pca-components", type=int, default=3, help="PCA components (default: 3)")
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--subset", default="both", help="both, verified, or bash-only")
    args = parser.parse_args()

    parsed_dir = Path(args.parsed_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Step 1: Load model records via common.py ──
    # This uses the SAME pipeline as RQ1/RQ2/RQ3
    print("[taxonomy] Loading model records via common.py pipeline...")
    inventory_dir = Path(args.inventory).parent.parent  # results/ directory
    inventory = load_model_inventory(inventory_dir)

    records: List[ModelRecord] = []
    subsets = ["bash-only", "verified"] if args.subset == "both" else [args.subset]

    for subset_name in subsets:
        for sub, model_dir in iter_parsed_model_dirs(parsed_dir, subset=subset_name):
            meta = inventory.get((sub, model_dir.name))
            if meta is None:
                continue
            try:
                record = load_model_record(sub, model_dir, metadata=meta)
            except (ValueError, Exception):
                continue
            if record is not None:
                records.append(record)

    print(f"[taxonomy] Loaded {len(records)} raw model records")

    # Apply quality filter (same as RQ2/RQ3)
    records = filter_records(
        records,
        include_zero_turn=False,
        require_action_reliable=True,
        exclude_unknown_format=True,
    )
    print(f"[taxonomy] After quality filter: {len(records)} model records")

    # ── Step 2: Extract 14 features per model ──
    all_features: List[Dict[str, Any]] = []
    for record in records:
        feat = model_record_to_features(record)
        feat.update({
            "subset": record.subset,
            "model_directory": record.model_name,
            "framework": record.framework,
            "format_type": record.format_type,
            "n_trajectories": record.total_trajectories,
            "median_turns": record.mean_turns,  # mean used as proxy
            "mean_turns": record.mean_turns,
            "resolution_rate": record.resolution_rate,
        })
        all_features.append(feat)

    print(f"[taxonomy] Extracted 14 features for {len(all_features)} models")

    # ── Step 3: Build feature matrix ──
    X = np.array([[f[fname] for fname in FEATURE_NAMES] for f in all_features])
    print(f"[taxonomy] Feature matrix: {X.shape}")

    # ── Step 4: z-score normalization ──
    scaler = StandardScaler().fit(X)
    X_scaled = scaler.transform(X)

    # ── Step 5: PCA ──
    n_components = args.pca_components
    pca = PCA(n_components=n_components).fit(X_scaled)
    X_pca = pca.transform(X_scaled)

    cum_var = sum(pca.explained_variance_ratio_)
    print(f"[taxonomy] PCA: {n_components} components, "
          f"explained variance = {[f'{v:.1%}' for v in pca.explained_variance_ratio_]} "
          f"(cumulative: {cum_var:.1%})")

    for pc_idx in range(n_components):
        loadings = sorted(
            [(pca.components_[pc_idx, j], FEATURE_NAMES[j]) for j in range(len(FEATURE_NAMES))],
            key=lambda x: abs(x[0]),
            reverse=True,
        )
        top3 = ", ".join(f"{n}({v:+.2f})" for v, n in loadings[:3])
        print(f"[taxonomy]   PC{pc_idx + 1} ({pca.explained_variance_ratio_[pc_idx]:.1%}): {top3}")

    # ── Step 6: k-means clustering ──
    k = args.k
    km = KMeans(n_clusters=k, random_state=args.random_state, n_init=10).fit(X_pca)
    sil = silhouette_score(X_pca, km.labels_)
    print(f"[taxonomy] k-means: k={k}, silhouette={sil:.3f}")

    # Sort clusters by PC1 mean for consistent naming
    cluster_order = sorted(range(k), key=lambda c: np.mean(X_pca[km.labels_ == c, 0]))
    name_map = {c: f"type_{rank + 1}" for rank, c in enumerate(cluster_order)}

    for i, feat in enumerate(all_features):
        feat["protocol_type"] = name_map[km.labels_[i]]

    type_counts = Counter(f["protocol_type"] for f in all_features)
    print(f"[taxonomy] Protocol type distribution:")
    for t in sorted(type_counts):
        members = [f for f in all_features if f["protocol_type"] == t]
        fws = sorted(set(f["framework"] for f in members))
        print(f"[taxonomy]   {t}: {type_counts[t]} models "
              f"({', '.join(fws[:5])}{'...' if len(fws) > 5 else ''})")

    # ── Step 7: Save outputs ──

    # taxonomy_trace_features.csv
    features_csv = output_dir / "taxonomy_trace_features.csv"
    fieldnames = (
        ["subset", "model_directory", "framework", "format_type", "protocol_type",
         "n_trajectories", "median_turns", "mean_turns", "resolution_rate"]
        + FEATURE_NAMES
    )
    with open(features_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(all_features)
    print(f"[taxonomy] Saved {features_csv}")

    # taxonomy_mapping.csv
    mapping_csv = output_dir / "taxonomy_mapping.csv"
    mapping_fields = (
        ["subset", "model_directory", "framework", "format_type", "protocol_type"]
        + FEATURE_NAMES
    )
    with open(mapping_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=mapping_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(all_features)
    print(f"[taxonomy] Saved {mapping_csv}")

    # taxonomy_thresholds.json
    config = {
        "method": f"pca{n_components}_kmeans{k}",
        "n_features": len(FEATURE_NAMES),
        "features": FEATURE_NAMES,
        "pca_components": n_components,
        "pca_explained_variance": pca.explained_variance_ratio_.tolist(),
        "pca_cumulative_variance": float(cum_var),
        "pca_loadings": pca.components_.tolist(),
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_std": scaler.scale_.tolist(),
        "kmeans_k": k,
        "kmeans_random_state": args.random_state,
        "kmeans_n_init": 10,
        "kmeans_centers_pca": km.cluster_centers_.tolist(),
        "silhouette": float(sil),
        "cluster_name_map": {str(c): name_map[c] for c in name_map},
        "type_counts": {name_map[c]: int(sum(km.labels_ == c)) for c in range(k)},
        "n_models": len(all_features),
    }
    thresholds_json = output_dir / "taxonomy_thresholds.json"
    with open(thresholds_json, "w") as f:
        json.dump(config, f, indent=2)
    print(f"[taxonomy] Saved {thresholds_json}")

    # ── Step 8: k sweep ──
    print(f"\n[taxonomy] Silhouette for k=2..7:")
    for test_k in range(2, 8):
        km_test = KMeans(n_clusters=test_k, random_state=args.random_state, n_init=10).fit(X_pca)
        sil_test = silhouette_score(X_pca, km_test.labels_)
        sizes = sorted([int(sum(km_test.labels_ == c)) for c in range(test_k)])
        marker = " ◄ selected" if test_k == k else ""
        print(f"[taxonomy]   k={test_k}: silhouette={sil_test:.3f}  sizes={sizes}{marker}")

    print(f"\n[taxonomy] Done. {len(all_features)} models → {k} protocol types.")


if __name__ == "__main__":
    main()

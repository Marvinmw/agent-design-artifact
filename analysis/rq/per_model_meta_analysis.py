#!/usr/bin/env python3
"""
Per-model meta-analysis: I² across 126 models (no taxonomy grouping).
+ Meta-regression with external moderators (framework, LLM family).

Eliminates taxonomy-pattern coupling by computing heterogeneity
at the model level, not the type level.
"""

import argparse
import csv
import json
import math
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    ModelRecord,
    iter_parsed_model_dirs,
    load_model_record,
    load_model_inventory,
    filter_records,
    load_trajectory_file,
    compute_trajectory_metrics,
    classify_turn_action,
)


# Features to test (same as RQ2 patterns + RQ3 continuous)
BINARY_PATTERNS = {
    "P1_navigate_before_modify": lambda t, th: _navigate_before_modify(t),
    "P2_moderate_exploration": lambda t, th: _moderate_exploration(t),
    "P3_shorter_cascades": lambda t, th: _shorter_cascades(t, th),
    "P4_early_recovery": lambda t, th: _early_recovery(t),
    "P5_shorter_trajectory": lambda t, th: _shorter_trajectory(t, th),
    "P6_low_late_entropy": lambda t, th: _low_late_entropy(t, th),
    "P7_test_after_modify": lambda t, th: _test_after_modify(t),
}

CONTINUOUS_FEATURES = [
    "explore_ratio", "modify_ratio", "test_ratio",
    "error_rate", "cascade_rate", "repetition_rate", "mean_turns",
    "cfg_motif_entropy", "cfg_transition_entropy", "cfg_self_loop_rate",
    "cfg_revisit_rate", "cfg_backtrack_rate", "cfg_post_error_motif_ratio",
]

MIN_TRAJECTORIES_PER_MODEL = 20
MIN_RESOLVED = 5
MIN_UNRESOLVED = 5


def _navigate_before_modify(traj):
    turns = traj.get("turns", [])
    if not turns:
        return False
    actions = [t.get("action_type", "unknown") for t in turns]
    first_mod = next((i for i, a in enumerate(actions) if a == "modification"), len(actions))
    return any(a in ("exploration", "navigation") for a in actions[:first_mod]) if first_mod > 0 else False


def _moderate_exploration(traj):
    turns = traj.get("turns", [])
    if not turns:
        return False
    actions = [t.get("action_type", "unknown") for t in turns]
    c = Counter(actions)
    ratio = (c.get("exploration", 0) + c.get("navigation", 0)) / len(actions)
    return 0.30 <= ratio <= 0.50


def _shorter_cascades(traj, thresholds):
    turns = traj.get("turns", [])
    errors = []
    for t in turns:
        obs = str(t.get("observation", "") or "")
        errors.append(any(p in obs.lower() for p in ["traceback", "error:", "failed", "exception"]))
    cascade_lens = []
    current = 0
    for e in errors:
        if e: current += 1
        elif current:
            cascade_lens.append(current)
            current = 0
    if current: cascade_lens.append(current)
    max_c = max(cascade_lens) if cascade_lens else 0
    return max_c <= thresholds.get("cascade_length_median", 2)


def _early_recovery(traj):
    turns = traj.get("turns", [])
    errors = []
    for t in turns:
        obs = str(t.get("observation", "") or "")
        errors.append(any(p in obs.lower() for p in ["traceback", "error:", "failed", "exception"]))
    first_err = next((i for i, e in enumerate(errors) if e), None)
    if first_err is None or first_err + 2 >= len(errors):
        return False
    return not errors[first_err + 1] or not errors[first_err + 2]


def _shorter_trajectory(traj, thresholds):
    turns = traj.get("turns", [])
    return len(turns) <= thresholds.get("turns_median", 27)


def _low_late_entropy(traj, thresholds):
    turns = traj.get("turns", [])
    n = len(turns)
    if n == 0: return False
    actions = [t.get("action_type", "unknown") for t in turns]
    last_30 = actions[max(0, int(0.7 * n)):]
    if not last_30: return False
    c = Counter(last_30)
    total = len(last_30)
    entropy = -sum((cnt/total) * math.log2(cnt/total) for cnt in c.values() if cnt > 0)
    return entropy <= thresholds.get("entropy_median", 1.35)


def _test_after_modify(traj):
    turns = traj.get("turns", [])
    actions = [t.get("action_type", "unknown") for t in turns]
    last_mod = max((i for i, a in enumerate(actions) if a == "modification"), default=-1)
    if last_mod < 0: return False
    return any(a == "test" for a in actions[last_mod+1:])


def _cfg_below_median(traj, thresholds, cfg_feature):
    """Check if a trajectory's CFG feature is below the bash-only median.
    Requires cfg_data to be attached to the trajectory dict at runtime."""
    val = traj.get(f"_cfg_{cfg_feature}", None)
    if val is None:
        return False
    return val <= thresholds.get(f"cfg_{cfg_feature}_median", 0)


def compute_thresholds(parsed_dir: Path, inventory, subset="bash-only"):
    """Compute median thresholds from bash-only subset."""
    turns_vals = []
    entropy_vals = []
    cascade_vals = []

    for sub, model_dir in iter_parsed_model_dirs(parsed_dir, subset=subset):
        meta = inventory.get((sub, model_dir.name))
        if meta is None: continue
        for fpath in sorted(model_dir.glob("*.json")):
            if fpath.name == "_summary.json": continue
            try:
                traj = load_trajectory_file(fpath)
            except: continue
            turns = traj.get("turns", [])
            n = len(turns)
            if n == 0: continue
            turns_vals.append(n)
            actions = [t.get("action_type", "unknown") for t in turns]
            last_30 = actions[max(0, int(0.7 * n)):]
            if last_30:
                c = Counter(last_30)
                total = len(last_30)
                entropy_vals.append(-sum((cnt/total)*math.log2(cnt/total) for cnt in c.values() if cnt > 0))
            errors = []
            for t in turns:
                obs = str(t.get("observation", "") or "")
                errors.append(any(p in obs.lower() for p in ["traceback", "error:", "failed", "exception"]))
            cascade_lens = []
            current = 0
            for e in errors:
                if e: current += 1
                elif current: cascade_lens.append(current); current = 0
            if current: cascade_lens.append(current)
            if cascade_lens: cascade_vals.append(max(cascade_lens))

    # Also compute CFG medians from bash-only CFG data
    cfg_path = parsed_dir.parent / "results" / "trajectory_cfg" / "trajectory_cfg_metrics.csv"
    cfg_revisit = []
    cfg_post_error = []
    cfg_backtrack = []
    if cfg_path.exists():
        for r in csv.DictReader(open(cfg_path)):
            if r.get("subset") != subset:
                continue
            try:
                cfg_revisit.append(float(r.get("revisit_rate", 0)))
                cfg_post_error.append(float(r.get("post_error_motif_ratio", 0)))
                cfg_backtrack.append(float(r.get("backtrack_rate", 0)))
            except:
                pass

    return {
        "turns_median": float(np.median(turns_vals)) if turns_vals else 27,
        "entropy_median": float(np.median(entropy_vals)) if entropy_vals else 1.35,
        "cascade_length_median": float(np.median(cascade_vals)) if cascade_vals else 2,
        "cfg_revisit_rate_median": float(np.median(cfg_revisit)) if cfg_revisit else 0.3,
        "cfg_post_error_motif_ratio_median": float(np.median(cfg_post_error)) if cfg_post_error else 0.4,
        "cfg_backtrack_rate_median": float(np.median(cfg_backtrack)) if cfg_backtrack else 0.1,
    }


def weighted_i2(effects, variances):
    """Compute I² from effect sizes and their variances."""
    effects = np.array(effects)
    variances = np.array(variances)
    weights = 1.0 / np.maximum(variances, 1e-10)
    weighted_mean = np.sum(weights * effects) / np.sum(weights)
    Q = np.sum(weights * (effects - weighted_mean)**2)
    k = len(effects)
    df = k - 1
    i2 = max(0, (Q - df) / Q) * 100 if Q > 0 else 0
    return i2, Q, df, weighted_mean


def meta_regression(effects, moderator_dummies):
    """Simple meta-regression: effects ~ moderator_dummies. Returns R²."""
    y = np.array(effects)
    X = np.array(moderator_dummies, dtype=float)
    if X.shape[1] == 0 or len(y) < X.shape[1] + 2:
        return 0.0, {}
    # Add intercept
    X_with_intercept = np.column_stack([np.ones(len(y)), X])
    try:
        beta, residuals, rank, sv = np.linalg.lstsq(X_with_intercept, y, rcond=None)
        y_pred = X_with_intercept @ beta
        ss_res = np.sum((y - y_pred)**2)
        ss_tot = np.sum((y - np.mean(y))**2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0
        return max(0, r2), dict(zip(["intercept"] + [f"mod_{i}" for i in range(X.shape[1])], beta))
    except:
        return 0.0, {}


def main():
    parser = argparse.ArgumentParser(description="Per-model meta-analysis (no taxonomy)")
    parser.add_argument("--parsed-dir", default="parsed_trajectories")
    parser.add_argument("--inventory", default="results/metadata/model_inventory.csv")
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--subset", default="both")
    parser.add_argument("--override-thresholds", default=None,
                        help="Path to JSON file containing thresholds dict; bypasses compute_thresholds()")
    parser.add_argument("--cascade-rate-min-length", type=int, default=3,
                        help="Minimum consecutive errors counted as a cascade for cascade_rate (default 3)")
    parser.add_argument("--export-trajectory-table", default=None,
                        help="Also write the tidy per-trajectory feature table (one row per "
                             "trajectory: config, framework, llm_family, instance_id, resolved, "
                             "13 continuous features, 7 binary patterns) to this CSV. Downstream "
                             "analyses (task-stratified effects, hierarchical models) consume it so "
                             "they inherit these feature definitions instead of re-deriving them.")
    parser.add_argument("--output-suffix", default="",
                        help="Suffix appended to output filenames (e.g., '_sensitivity')")
    args = parser.parse_args()

    parsed_dir = Path(args.parsed_dir)
    output_dir = Path(args.output_dir) / "per_model_meta"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load inventory
    print("[meta] Loading inventory...")
    inv_dir = Path(args.inventory).parent.parent
    inventory = load_model_inventory(inv_dir)

    # Load model records
    print("[meta] Loading model records...")
    records = []
    subsets = ["bash-only", "verified"] if args.subset == "both" else [args.subset]
    for subset_name in subsets:
        for sub, model_dir in iter_parsed_model_dirs(parsed_dir, subset=subset_name):
            meta = inventory.get((sub, model_dir.name))
            if meta is None: continue
            try:
                record = load_model_record(sub, model_dir, metadata=meta)
            except: continue
            if record is not None:
                records.append(record)

    records = filter_records(records, include_zero_turn=False,
                            require_action_reliable=True, exclude_unknown_format=True)
    print(f"[meta] {len(records)} models after filter")

    # Compute thresholds from bash-only (or load from override file)
    if args.override_thresholds:
        print(f"[meta] Loading thresholds from {args.override_thresholds}")
        with open(args.override_thresholds) as f:
            thresholds = json.load(f)
    else:
        print("[meta] Computing bash-only thresholds...")
        thresholds = compute_thresholds(parsed_dir, inventory, subset="bash-only")
    print(f"[meta] Thresholds: {thresholds}")

    # Cascade definition parameter
    cascade_min = args.cascade_rate_min_length

    # Load CFG data if available
    cfg_data = {}
    cfg_path = Path(args.output_dir) / "trajectory_cfg" / "trajectory_cfg_metrics.csv"
    if cfg_path.exists():
        for r in csv.DictReader(open(cfg_path)):
            key = (r.get("subset",""), r.get("model_name",""), r.get("instance_id",""))
            cfg_data[key] = r
        print(f"[meta] Loaded {len(cfg_data)} CFG metrics")

    # Load all trajectories and compute per-model effects
    print("[meta] Loading trajectories and computing per-model effects...")

    model_data = defaultdict(lambda: {"trajs": [], "framework": "", "llm_family": "", "llm_series": ""})

    for record in records:
        key = f"{record.subset}/{record.model_name}"
        model_data[key]["framework"] = record.framework
        model_data[key]["llm_family"] = record.llm_family
        model_data[key]["llm_series"] = record.llm_series

    for subset_name in subsets:
        for sub, model_dir in iter_parsed_model_dirs(parsed_dir, subset=subset_name):
            key = f"{sub}/{model_dir.name}"
            if key not in model_data:
                continue
            for fpath in sorted(model_dir.glob("*.json")):
                if fpath.name == "_summary.json": continue
                try:
                    traj = load_trajectory_file(fpath)
                except: continue
                turns = traj.get("turns", [])
                n = len(turns)
                if n == 0: continue

                resolved = bool(traj.get("resolved", False))
                actions = [t.get("action_type", "unknown") for t in turns]
                c = Counter(actions)
                instance_id = traj.get("instance_id", fpath.stem)

                # Continuous features
                feat = {
                    "_subset": sub,
                    "_model": model_dir.name,
                    "_instance_id": instance_id,
                    "resolved": resolved,
                    "explore_ratio": (c.get("exploration",0) + c.get("navigation",0)) / n,
                    "modify_ratio": c.get("modification",0) / n,
                    "test_ratio": c.get("test",0) / n,
                    "error_rate": sum(1 for t in turns if any(p in str(t.get("observation","")).lower() for p in ["traceback","error:","failed","exception"])) / n,
                    "cascade_rate": 0,
                    "repetition_rate": 0,
                    "mean_turns": n,
                }

                # Cascade rate
                errors = [any(p in str(t.get("observation","")).lower() for p in ["traceback","error:","failed","exception"]) for t in turns]
                cascade_lens = []
                current = 0
                for e in errors:
                    if e: current += 1
                    elif current: cascade_lens.append(current); current = 0
                if current: cascade_lens.append(current)
                feat["cascade_rate"] = 1 if any(cl >= cascade_min for cl in cascade_lens) else 0

                # Repetition
                repeated = 0
                prev = None
                for t in turns:
                    act = str(t.get("action", ""))
                    if prev and act and act == prev: repeated += 1
                    prev = act if act else prev
                feat["repetition_rate"] = repeated / max(n-1, 1)

                # CFG features
                cfg_key = (sub, model_dir.name, instance_id)
                cfg = cfg_data.get(cfg_key, {})
                for cf in ["cfg_motif_entropy", "cfg_transition_entropy", "cfg_self_loop_rate",
                           "cfg_revisit_rate", "cfg_backtrack_rate", "cfg_post_error_motif_ratio"]:
                    raw_key = cf.replace("cfg_", "")
                    feat[cf] = float(cfg.get(raw_key, 0)) if cfg else 0

                # Attach the CFG metrics to the trajectory record.
                traj["_cfg_revisit_rate"] = feat.get("cfg_revisit_rate", 0)
                traj["_cfg_post_error_motif_ratio"] = feat.get("cfg_post_error_motif_ratio", 0)
                traj["_cfg_backtrack_rate"] = feat.get("cfg_backtrack_rate", 0)

                # Binary patterns
                for pname, pfunc in BINARY_PATTERNS.items():
                    feat[pname] = pfunc(traj, thresholds)

                model_data[key]["trajs"].append(feat)

    print(f"[meta] Loaded trajectories for {len(model_data)} models")

    if args.export_trajectory_table:
        tt_path = Path(args.export_trajectory_table)
        tt_path.parent.mkdir(parents=True, exist_ok=True)
        cols = (["subset", "model", "framework", "llm_family", "llm_series", "instance_id", "resolved"]
                + CONTINUOUS_FEATURES + list(BINARY_PATTERNS))
        n_rows = 0
        with open(tt_path, "w", newline="") as _fh:
            _w = csv.DictWriter(_fh, fieldnames=cols, extrasaction="ignore")
            _w.writeheader()
            for _key, _md in model_data.items():
                for _f in _md["trajs"]:
                    _row = dict(_f)
                    _row["subset"] = _f["_subset"]
                    _row["model"] = _f["_model"]
                    _row["instance_id"] = _f["_instance_id"]
                    _row["framework"] = _md["framework"]
                    _row["llm_family"] = _md["llm_family"]
                    _row["llm_series"] = _md["llm_series"]
                    _w.writerow(_row)
                    n_rows += 1
        print(f"[meta] Exported per-trajectory table: {n_rows} rows -> {tt_path}")

    # ── Compute per-model effect sizes ──
    print("[meta] Computing per-model effect sizes...")

    # RQ2: Binary patterns
    rq2_results = []
    for pname in BINARY_PATTERNS:
        model_effects = []
        model_variances = []
        model_info = []

        for model_key, mdata in model_data.items():
            trajs = mdata["trajs"]
            if len(trajs) < MIN_TRAJECTORIES_PER_MODEL:
                continue
            resolved = [t for t in trajs if t["resolved"]]
            unresolved = [t for t in trajs if not t["resolved"]]
            if len(resolved) < MIN_RESOLVED or len(unresolved) < MIN_UNRESOLVED:
                continue

            # 2x2 table: pattern x resolved
            a = sum(1 for t in resolved if t[pname])
            b = sum(1 for t in resolved if not t[pname])
            c_val = sum(1 for t in unresolved if t[pname])
            d = sum(1 for t in unresolved if not t[pname])
            n_total = a + b + c_val + d

            if n_total == 0 or (a+c_val) == 0 or (b+d) == 0:
                continue

            # Signed Cramér's V
            table = np.array([[a, b], [c_val, d]])
            try:
                chi2, p, _, _ = stats.chi2_contingency(table, correction=False)
                v = math.sqrt(chi2 / n_total) if n_total > 0 else 0
                # Sign: positive if pattern associates with success
                prop_resolved_with = a / (a + c_val) if (a + c_val) > 0 else 0
                prop_resolved_without = b / (b + d) if (b + d) > 0 else 0
                if prop_resolved_with < prop_resolved_without:
                    v = -v
                var_v = (1 - v**2)**2 / max(n_total - 1, 1)
                model_effects.append(v)
                model_variances.append(var_v)
                model_info.append({"model": model_key, "framework": mdata["framework"],
                                   "llm_family": mdata["llm_family"]})
            except:
                continue

        if len(model_effects) < 10:
            continue

        i2, Q, df, wmean = weighted_i2(model_effects, model_variances)
        pos = sum(1 for e in model_effects if e > 0.01)
        neg = sum(1 for e in model_effects if e < -0.01)

        # Meta-regression: framework
        frameworks = sorted(set(m["framework"] for m in model_info))
        fw_map = {fw: i for i, fw in enumerate(frameworks)}
        if len(frameworks) > 1:
            fw_dummies = np.zeros((len(model_info), len(frameworks) - 1))
            for i, m in enumerate(model_info):
                idx = fw_map[m["framework"]]
                if idx > 0:
                    fw_dummies[i, idx - 1] = 1
            fw_r2, _ = meta_regression(model_effects, fw_dummies)
        else:
            fw_r2 = 0

        # Meta-regression: LLM family
        families = sorted(set(m["llm_family"] for m in model_info))
        fam_map = {f: i for i, f in enumerate(families)}
        if len(families) > 1:
            fam_dummies = np.zeros((len(model_info), len(families) - 1))
            for i, m in enumerate(model_info):
                idx = fam_map[m["llm_family"]]
                if idx > 0:
                    fam_dummies[i, idx - 1] = 1
            llm_r2, _ = meta_regression(model_effects, fam_dummies)
        else:
            llm_r2 = 0

        rq2_results.append({
            "pattern": pname,
            "n_models": len(model_effects),
            "i2": round(i2, 2),
            "Q": round(Q, 1),
            "weighted_mean": round(wmean, 4),
            "models_positive": pos,
            "models_negative": neg,
            "effect_min": round(min(model_effects), 4),
            "effect_max": round(max(model_effects), 4),
            "fw_r2": round(fw_r2, 4),
            "llm_r2": round(llm_r2, 4),
        })

    # RQ3: Continuous features
    rq3_results = []
    for feature in CONTINUOUS_FEATURES:
        model_effects = []
        model_variances = []
        model_info = []

        for model_key, mdata in model_data.items():
            trajs = mdata["trajs"]
            if len(trajs) < MIN_TRAJECTORIES_PER_MODEL:
                continue
            resolved_vals = [t[feature] for t in trajs if t["resolved"] and feature in t]
            unresolved_vals = [t[feature] for t in trajs if not t["resolved"] and feature in t]
            if len(resolved_vals) < MIN_RESOLVED or len(unresolved_vals) < MIN_UNRESOLVED:
                continue

            try:
                u_stat, p = stats.mannwhitneyu(resolved_vals, unresolved_vals, alternative='two-sided')
                n1, n2 = len(resolved_vals), len(unresolved_vals)
                r = 1 - (2 * u_stat) / (n1 * n2)
                var_r = (1 - r**2)**2 / (n1 + n2 - 1) if (n1 + n2) > 1 else 1.0
                model_effects.append(r)
                model_variances.append(var_r)
                model_info.append({"model": model_key, "framework": mdata["framework"],
                                   "llm_family": mdata["llm_family"]})
            except:
                continue

        if len(model_effects) < 10:
            continue

        i2, Q, df, wmean = weighted_i2(model_effects, model_variances)
        pos = sum(1 for e in model_effects if e > 0.01)
        neg = sum(1 for e in model_effects if e < -0.01)

        # Meta-regression: framework
        frameworks = sorted(set(m["framework"] for m in model_info))
        fw_map = {fw: i for i, fw in enumerate(frameworks)}
        if len(frameworks) > 1:
            fw_dummies = np.zeros((len(model_info), len(frameworks) - 1))
            for i, m in enumerate(model_info):
                idx = fw_map[m["framework"]]
                if idx > 0: fw_dummies[i, idx - 1] = 1
            fw_r2, _ = meta_regression(model_effects, fw_dummies)
        else:
            fw_r2 = 0

        # Meta-regression: LLM family
        families = sorted(set(m["llm_family"] for m in model_info))
        fam_map = {f: i for i, f in enumerate(families)}
        if len(families) > 1:
            fam_dummies = np.zeros((len(model_info), len(families) - 1))
            for i, m in enumerate(model_info):
                idx = fam_map[m["llm_family"]]
                if idx > 0: fam_dummies[i, idx - 1] = 1
            llm_r2, _ = meta_regression(model_effects, fam_dummies)
        else:
            llm_r2 = 0

        rq3_results.append({
            "feature": feature,
            "n_models": len(model_effects),
            "i2": round(i2, 2),
            "Q": round(Q, 1),
            "weighted_mean": round(wmean, 4),
            "models_positive": pos,
            "models_negative": neg,
            "effect_min": round(min(model_effects), 4),
            "effect_max": round(max(model_effects), 4),
            "fw_r2": round(fw_r2, 4),
            "llm_r2": round(llm_r2, 4),
        })

    # ── Save results ──
    print("[meta] Saving results...")

    rq2_out = output_dir / f"rq2_per_model{args.output_suffix}.csv"
    rq3_out = output_dir / f"rq3_per_model{args.output_suffix}.csv"

    with open(rq2_out, "w", newline="") as f:
        if rq2_results:
            writer = csv.DictWriter(f, fieldnames=rq2_results[0].keys())
            writer.writeheader()
            writer.writerows(rq2_results)

    with open(rq3_out, "w", newline="") as f:
        if rq3_results:
            writer = csv.DictWriter(f, fieldnames=rq3_results[0].keys())
            writer.writeheader()
            writer.writerows(rq3_results)

    summary = {
        "method": "per_model_meta_analysis",
        "n_models_total": len(records),
        "min_trajectories_per_model": MIN_TRAJECTORIES_PER_MODEL,
        "rq2_patterns": len(rq2_results),
        "rq3_features": len(rq3_results),
    }
    with open(output_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    # ── Print summary ──
    print(f"\n{'='*80}")
    print("Per-Model Meta-Analysis Results (NO taxonomy coupling)")
    print(f"{'='*80}")

    print(f"\nRQ2: Binary Patterns (per-model I², N=models)")
    print(f"{'Pattern':35s} {'N':>4s} {'I²':>7s} {'Pos':>5s} {'Neg':>5s} {'FW R²':>7s} {'LLM R²':>8s}")
    print("-" * 75)
    for r in rq2_results:
        print(f"  {r['pattern']:33s} {r['n_models']:3d}  {r['i2']:5.1f}%  {r['models_positive']:4d}  {r['models_negative']:4d}  {r['fw_r2']:6.1%}  {r['llm_r2']:7.1%}")

    print(f"\nRQ3: Continuous Features (per-model I², N=models)")
    print(f"{'Feature':30s} {'N':>4s} {'I²':>7s} {'Pos':>5s} {'Neg':>5s} {'FW R²':>7s} {'LLM R²':>8s}")
    print("-" * 75)
    for r in rq3_results:
        print(f"  {r['feature']:28s} {r['n_models']:3d}  {r['i2']:5.1f}%  {r['models_positive']:4d}  {r['models_negative']:4d}  {r['fw_r2']:6.1%}  {r['llm_r2']:7.1%}")

    print(f"\n[meta] Done. Results in {output_dir}/")


if __name__ == "__main__":
    main()

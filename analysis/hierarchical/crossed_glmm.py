#!/usr/bin/env python3
"""Crossed hierarchical model with configuration-specific slopes.

    resolved ~ z(feature) + (1 | task) + (1 | configuration) + (z(feature) | configuration)

Three quantities come out of one fit:
  * the global fixed slope, with task difficulty absorbed by the task random effect;
  * the dispersion of per-configuration slopes (SD of the configuration slope effect);
  * the model-implied share of configurations whose total slope has the opposite sign,
    Phi(-|global| / sd_slope), a population quantity rather than a count.

Fitted with `statsmodels.BinomialBayesMixedGLM` (variational Bayes). A fit is reported as
not converged when the optimiser emits a "did not converge" warning.

Usage:
    python3 analysis/hierarchical/crossed_glmm.py --table <trajectory_table.csv> --core-tasks-only \\
        --vb-maxiter 6000 [--features a,b] --out-dir <dir>
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("EF_ROOT") or Path(__file__).resolve().parents[2])

CONTINUOUS = ["mean_turns", "error_rate", "test_ratio", "explore_ratio", "modify_ratio",
              "repetition_rate", "cascade_rate", "cfg_motif_entropy", "cfg_transition_entropy",
              "cfg_self_loop_rate", "cfg_revisit_rate", "cfg_backtrack_rate",
              "cfg_post_error_motif_ratio"]


def fit_one(df: pd.DataFrame, feature: str, seed: int = 20260828, vb_maxiter: int = 3000):
    from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM

    d = df[["resolved", "config", "instance_id", feature]].dropna().copy()
    # z-score the feature so the slope is per standard deviation and the VB prior is well scaled
    sd = d[feature].std()
    if not np.isfinite(sd) or sd == 0:
        return None
    d["z"] = (d[feature] - d[feature].mean()) / sd
    d["y"] = d["resolved"].astype(int)

    vc = {
        "task": "0 + C(instance_id)",          # issue-level (task) random intercept
        "cfg": "0 + C(config)",                # configuration random intercept
        "cfg_slope": "0 + C(config):z",        # configuration-specific random slope
    }
    t0 = time.time()
    model = BinomialBayesMixedGLM.from_formula("y ~ z", vc, d)
    # The task random effect has thousands of levels; the default optimiser budget is
    # not enough for it to converge, so raise it and record whether it did.
    import warnings
    with warnings.catch_warnings(record=True) as _w:
        warnings.simplefilter("always")
        res = model.fit_vb(verbose=False, minim_opts={"maxiter": vb_maxiter, "maxfun": vb_maxiter * 4})
        converged = not any("did not converge" in str(x.message) for x in _w)
    elapsed = time.time() - t0

    names = list(res.model.vc_names) if hasattr(res.model, "vc_names") else []
    # variance-component posterior means are stored as log-sd in vcp_mean
    vcp = dict(zip(res.model.vcp_names, np.asarray(res.vcp_mean)))
    sds = {k: float(np.exp(v)) for k, v in vcp.items()}

    # per-configuration slopes: the vc random effects whose name starts with cfg_slope
    slopes = {}
    if hasattr(res, "vc_mean"):
        vc_mean = np.asarray(res.vc_mean)
        for nm, val in zip(names, vc_mean):
            if nm.startswith("cfg_slope"):
                cfg = nm.split("[", 1)[1].rstrip("]") if "[" in nm else nm
                slopes[cfg] = float(val)

    fixed = dict(zip(res.model.exog_names, np.asarray(res.fe_mean)))
    global_slope = float(fixed.get("z", np.nan))
    total = [global_slope + s for s in slopes.values()] if slopes else []

    # Model-implied direction split. The per-configuration slope deviations are
    # N(0, sd_cfg_slope^2) around the global slope, so the share of configurations whose
    # total slope has the opposite sign is Phi(-|global| / sd). It is computed from the
    # fitted variance component, so it does not require the per-configuration random-effect
    # vectors to be matched to configuration names, and it is the quantity comparable to the
    # rank-based direction split.
    from math import erf, sqrt
    sd_slope = sds.get("cfg_slope", float("nan"))
    if np.isfinite(sd_slope) and sd_slope > 0 and np.isfinite(global_slope):
        z = -abs(global_slope) / sd_slope
        implied_minority = 0.5 * (1.0 + erf(z / sqrt(2)))
    else:
        implied_minority = float("nan")

    return {
        "feature": feature,
        "n_rows": int(len(d)),
        "n_configs": int(d["config"].nunique()),
        "n_tasks": int(d["instance_id"].nunique()),
        "global_slope_per_sd": round(global_slope, 4),
        "sd_task_intercept": round(sds.get("task", float("nan")), 4),
        "sd_cfg_intercept": round(sds.get("cfg", float("nan")), 4),
        "sd_cfg_slope": round(sds.get("cfg_slope", float("nan")), 4),
        "n_cfg_slopes": len(slopes),
        "cfg_slope_pos": int(sum(1 for s in total if s > 0)),
        "cfg_slope_neg": int(sum(1 for s in total if s < 0)),
        "cfg_slope_minority_share": round(min(sum(1 for s in total if s > 0),
                                              sum(1 for s in total if s < 0)) / len(total), 4) if total else "",
        "implied_minority_share": round(implied_minority, 4) if np.isfinite(implied_minority) else "",
        "implied_minority_configs": int(round(implied_minority * d["config"].nunique())) if np.isfinite(implied_minority) else "",
        "fit_seconds": round(elapsed, 1),
        "converged": bool(converged),
    }, slopes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default=str(ROOT / "data" / "trajectory_table.csv"))
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "hierarchical" / "crossed_glmm"))
    ap.add_argument("--features", default=",".join(CONTINUOUS))
    ap.add_argument("--max-rows", type=int, default=0, help="0 = use all rows")
    ap.add_argument("--core-tasks-only", action="store_true",
                    help="Restrict to tasks covered by >=90%% of configurations. The raw "
                         "instance_id space carries ~3.3k filename variants seen under a "
                         "single configuration; as random-effect levels they contribute no "
                         "information and stop the VB fit converging.")
    ap.add_argument("--vb-maxiter", type=int, default=3000)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.table)
    df["config"] = df["subset"].astype(str) + "/" + df["model"].astype(str)
    df["resolved"] = df["resolved"].astype(str).str.lower().isin(["true", "1"])
    if args.core_tasks_only:
        cov = df.groupby("instance_id")["config"].nunique()
        core = set(cov[cov >= 0.90 * df["config"].nunique()].index)
        before = len(df)
        df = df[df["instance_id"].isin(core)]
        print(f"[e4] core-task restriction: {before} -> {len(df)} rows, {len(core)} tasks")
    if args.max_rows and len(df) > args.max_rows:
        df = df.sample(args.max_rows, random_state=20260828)
    print(f"[e4] {len(df)} rows, {df['config'].nunique()} configs, {df['instance_id'].nunique()} tasks")

    summaries, all_slopes = [], []
    for feat in args.features.split(","):
        feat = feat.strip()
        if feat not in df.columns:
            print(f"[e4] skip {feat}: not in table")
            continue
        try:
            out = fit_one(df, feat, vb_maxiter=args.vb_maxiter)
        except Exception as exc:  # noqa: BLE001 - record the failure and continue
            print(f"[e4] FAILED {feat}: {type(exc).__name__}: {exc}")
            summaries.append({"feature": feat, "n_rows": "", "error": f"{type(exc).__name__}: {exc}"})
            continue
        if out is None:
            print(f"[e4] skip {feat}: degenerate")
            continue
        s, slopes = out
        summaries.append(s)
        for cfg, v in slopes.items():
            all_slopes.append({"feature": feat, "config": cfg, "slope_deviation": round(v, 5)})
        print(f"[e4] {feat}: global={s['global_slope_per_sd']} sd_cfg_slope={s['sd_cfg_slope']} "
              f"implied_minority={s['implied_minority_share']} ({s['implied_minority_configs']} configs) "
              f"converged={s['converged']} ({s['fit_seconds']}s)")

    if summaries:
        keys = sorted({k for s in summaries for k in s})
        with (out_dir / "crossed_glmm_summary.csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(summaries)
    if all_slopes:
        with (out_dir / "crossed_glmm_config_slopes.csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(all_slopes[0].keys()))
            w.writeheader()
            w.writerows(all_slopes)
    print(f"[e4] wrote {out_dir / 'crossed_glmm_summary.csv'}")


if __name__ == "__main__":
    main()

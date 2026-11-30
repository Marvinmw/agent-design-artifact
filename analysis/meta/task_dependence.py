#!/usr/bin/env python3
"""Task-dependence checks for the per-configuration meta-analysis (A3 / A5 / A6).

All three checks share one input (a tidy per-trajectory table with subset, model,
instance_id, resolved and the feature columns) and one unit of analysis (the
per-configuration effect), so they are computed together with identical feature
definitions and inclusion filters.

A5  High-overlap task subsets.
    Re-runs the per-configuration meta-analysis restricted to nested task subsets:
      FULL  every task
      S90   tasks covered by >= 90% of configurations
      S95   tasks covered by >= 95% of configurations
      S100  tasks covered by every retained configuration
    Reports the movement in I^2, direction split and pooled effect.

A6  Difficulty-stratified contrasts, in the rank-based paradigm.
    Stratifying a single configuration by individual task is undefined here (each
    configuration runs each task once). Tasks are therefore stratified by difficulty:
    each task's difficulty is its resolution rate across the other configurations
    (leave-one-configuration-out), tasks are cut into tertiles, and each configuration's
    effect is recomputed as a van Elteren stratified rank statistic over those strata.
    A global van Elteren statistic stratified by exact task, pooled across
    configurations, is also reported.

A3  Task-robust x sign intersection.
    Among configurations whose effect survives a task-blocked bootstrap, the sign split.

Usage:
    python3 analysis/meta/task_dependence.py --table <trajectory_table.csv> \\
        --only {all,a5a6,a3,binary} --out-dir <dir>
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

# The per-configuration variance is the one the main analysis uses: the Hanley-McNeil form
# rather than the analytic rank-biserial approximation, whose bias is correlated with
# resolved/unresolved balance. Imported rather than re-derived so there is a single
# implementation.
from imbalance_aware_variance import hm_var

ROOT = Path(os.environ.get("EF_ROOT") or Path(__file__).resolve().parents[2])

CONTINUOUS = ["explore_ratio", "modify_ratio", "test_ratio", "error_rate", "cascade_rate",
              "repetition_rate", "mean_turns", "cfg_motif_entropy", "cfg_transition_entropy",
              "cfg_self_loop_rate", "cfg_revisit_rate", "cfg_backtrack_rate",
              "cfg_post_error_motif_ratio"]

# The task-dependence checks are applied to the main RQ2/RQ3
# meta-analysis. The continuous list above covers RQ3 only; these seven are RQ2's binary
# patterns, carried here so both halves of the paper get the same subsets and the same
# difficulty strata. A thresholded pattern is not validated by a check on the underlying
# continuous feature, which is why they need their own pass.
BINARY = ["P1_navigate_before_modify", "P2_moderate_exploration", "P3_shorter_cascades",
          "P4_early_recovery", "P5_shorter_trajectory", "P6_low_late_entropy",
          "P7_test_after_modify"]
MIN_CONFIGS_BINARY = 10   # same minimum as per_model_meta_analysis.py applies to RQ2
MIN_TRAJ, MIN_RES, MIN_UNRES = 20, 5, 5
N_BOOT_TASK = 300
RNG_SEED = 20260828


def rank_biserial(x_res, x_unres):
    """Positive r = LOWER feature value associated with resolution (paper's convention)."""
    n1, n2 = len(x_res), len(x_unres)
    if n1 == 0 or n2 == 0:
        return None, None
    u = stats.mannwhitneyu(x_res, x_unres, alternative="two-sided").statistic
    r = 1.0 - 2.0 * u / (n1 * n2)
    return r, hm_var(r, n1, n2)


def van_elteren(values, outcomes, strata):
    """Stratified rank-biserial: pool the Mann-Whitney U statistics across strata.

    r = 1 - 2U/(n1 n2) within a stratum, so the estimator that combines strata without
    reweighting artefacts is the one that pools numerator and denominator:

        r_stratified = 1 - 2 * sum_h U_h / sum_h (n1_h * n2_h)

    i.e. each stratum contributes in proportion to the number of resolved-vs-unresolved
    pairs it actually contains. Van Elteren's 1/(n_h+1) weights are not used to average
    the per-stratum r: they belong to the standardized within-stratum Wilcoxon statistic,
    and averaging effect sizes with them would give the smallest stratum the largest
    weight. Strata lacking either outcome contribute nothing, which is what keeps this
    well defined where a per-task split is not.
    """
    by = defaultdict(lambda: ([], []))
    for v, o, s in zip(values, outcomes, strata):
        by[s][0 if o else 1].append(v)
    u_sum = 0.0
    pair_sum = 0.0
    n_sum = 0
    used = 0
    for s, (res, unres) in by.items():
        if not res or not unres:
            continue
        u = stats.mannwhitneyu(res, unres, alternative="two-sided").statistic
        u_sum += float(u)
        pair_sum += len(res) * len(unres)
        n_sum += len(res) + len(unres)
        used += 1
    if pair_sum == 0:
        return None, 0
    return 1.0 - 2.0 * u_sum / pair_sum, used


def i2_from(effects, variances):
    e = np.asarray(effects, float)
    v = np.asarray(variances, float)
    w = 1.0 / np.maximum(v, 1e-12)
    mu = float(np.sum(w * e) / np.sum(w))
    Q = float(np.sum(w * (e - mu) ** 2))
    k = len(e)
    i2 = max(0.0, (Q - (k - 1)) / Q) * 100 if Q > 0 else 0.0
    return i2, mu, Q


def load_table(path: Path):
    rows = []
    with path.open() as fh:
        for r in csv.DictReader(fh):
            rows.append(r)
    return rows


def per_config_effects(rows, feature, task_filter=None, strata_map=None):
    """Return {config: (effect, variance, n)} using either a plain or stratified estimator."""
    by_cfg = defaultdict(list)
    for r in rows:
        if task_filter is not None and r["instance_id"] not in task_filter:
            continue
        by_cfg[f"{r['subset']}/{r['model']}"].append(r)
    out = {}
    for cfg, rs in by_cfg.items():
        if len(rs) < MIN_TRAJ:
            continue
        res = [r for r in rs if r["resolved"] in ("True", "true", "1")]
        unres = [r for r in rs if r not in res]
        if len(res) < MIN_RES or len(unres) < MIN_UNRES:
            continue
        try:
            vals = [float(r[feature]) for r in rs]
        except (KeyError, ValueError):
            continue
        outs = [r["resolved"] in ("True", "true", "1") for r in rs]
        if strata_map is None:
            xr = [v for v, o in zip(vals, outs) if o]
            xu = [v for v, o in zip(vals, outs) if not o]
            eff, var = rank_biserial(xr, xu)
            if eff is None:
                continue
            out[cfg] = (eff, var, len(rs))
        else:
            st_ = [strata_map.get(r["instance_id"], "NA") for r in rs]
            eff, used = van_elteren(vals, outs, st_)
            if eff is None or used < 2:
                continue
            out[cfg] = (eff, hm_var(eff, len(res), len(unres)), len(rs))
    return out


def summarise(effects_map):
    if len(effects_map) < 3:
        return None
    e = [v[0] for v in effects_map.values()]
    v = [v[1] for v in effects_map.values()]
    i2, mu, Q = i2_from(e, v)
    return {"K": len(e), "i2": round(i2, 2), "pooled": round(mu, 4),
            "n_pos": sum(1 for x in e if x > 0), "n_neg": sum(1 for x in e if x < 0)}


def signed_cramers_v(a, b, c, d):
    """Signed Cramer's V on the 2x2 (resolved x pattern) table, replicating
    per_model_meta_analysis.py exactly: rows = resolved/unresolved, columns =
    pattern present/absent, sign positive when the pattern co-occurs with resolution,
    variance (1-V^2)^2/(n-1) -- the binary variance the paper uses (the
    Hanley-McNeil variance applies to the continuous rank-biserial only)."""
    n_total = a + b + c + d
    if n_total == 0 or (a + c) == 0 or (b + d) == 0:
        return None, None
    chi2, _, _, _ = stats.chi2_contingency(np.array([[a, b], [c, d]]), correction=False)
    v = math.sqrt(chi2 / n_total)
    if (a / (a + c)) < (b / (b + d)):
        v = -v
    return v, (1 - v ** 2) ** 2 / max(n_total - 1, 1)


def mantel_haenszel_v(tables):
    """Difficulty-stratified analogue of signed Cramer's V: the Mantel-Haenszel
    statistic over the per-stratum 2x2 tables, put back on the V scale as
    sign * sqrt(chi2_MH / N). This is the binary counterpart of the van Elteren
    statistic used for the continuous features, so the two a6 passes answer the same
    question on the same strata. Tables with a zero margin carry no information and
    are skipped, as in the unstratified estimator."""
    num = 0.0
    var = 0.0
    n_used = 0
    used = 0
    for (a, b, c, d) in tables:
        n = a + b + c + d
        if n < 2 or (a + c) == 0 or (b + d) == 0 or (a + b) == 0 or (c + d) == 0:
            continue
        r1, r2 = a + b, c + d          # resolved / unresolved
        m1, m2 = a + c, b + d          # pattern present / absent
        num += a - (r1 * m1) / n
        var += (r1 * r2 * m1 * m2) / (n * n * (n - 1))
        n_used += n
        used += 1
    if used < 2 or var <= 0 or n_used < 2:
        return None, None, used
    chi2 = (num ** 2) / var
    v = math.sqrt(chi2 / n_used)
    if num < 0:
        v = -v
    return v, (1 - v ** 2) ** 2 / max(n_used - 1, 1), used


def per_config_effects_binary(rows, pattern, task_filter=None, strata_map=None):
    """{config: (effect, variance, n)} for one binary pattern, under the same
    MIN_TRAJ / MIN_RES / MIN_UNRES filters the continuous path uses."""
    by_cfg = defaultdict(list)
    for r in rows:
        if task_filter is not None and r["instance_id"] not in task_filter:
            continue
        by_cfg[f"{r['subset']}/{r['model']}"].append(r)
    out = {}
    truthy = ("True", "true", "1")
    for cfg, rs in by_cfg.items():
        if len(rs) < MIN_TRAJ:
            continue
        try:
            flags = [r[pattern] in truthy for r in rs]
        except KeyError:
            continue
        outs = [r["resolved"] in truthy for r in rs]
        if sum(outs) < MIN_RES or len(outs) - sum(outs) < MIN_UNRES:
            continue
        if strata_map is None:
            a = sum(1 for f, o in zip(flags, outs) if o and f)
            b = sum(1 for f, o in zip(flags, outs) if o and not f)
            c = sum(1 for f, o in zip(flags, outs) if not o and f)
            d = sum(1 for f, o in zip(flags, outs) if not o and not f)
            eff, var = signed_cramers_v(a, b, c, d)
            if eff is None:
                continue
            out[cfg] = (eff, var, len(rs))
        else:
            cells = defaultdict(lambda: [0, 0, 0, 0])
            for r, f, o in zip(rs, flags, outs):
                st = strata_map.get(r["instance_id"], "NA")
                cells[st][(0 if o else 2) + (0 if f else 1)] += 1
            eff, var, used = mantel_haenszel_v([tuple(v) for v in cells.values()])
            if eff is None or used < 2:
                continue
            out[cfg] = (eff, var, len(rs))
    return out


def run_binary(rows, subsets, core, strata_map, out_dir):
    """A5 + A6 for the seven binary patterns, on the subsets and strata the
    continuous pass just built."""
    a5_rows, a6_rows = [], []
    for pat in BINARY:
        base = per_config_effects_binary(rows, pat)
        b = summarise(base)
        if not b or b["K"] < MIN_CONFIGS_BINARY:
            print(f"[binary] {pat}: skipped (K={b['K'] if b else 0} < {MIN_CONFIGS_BINARY})")
            continue
        for name, tf in subsets.items():
            m = per_config_effects_binary(rows, pat, task_filter=tf)
            s = summarise(m)
            if s and s["K"] >= MIN_CONFIGS_BINARY:
                a5_rows.append({"feature": pat, "subset": name, **s})
        strat = per_config_effects_binary(rows, pat, task_filter=core, strata_map=strata_map)
        s6 = summarise(strat)
        if s6 and s6["K"] >= MIN_CONFIGS_BINARY:
            a6_rows.append({"feature": pat,
                            "unstratified_i2": b["i2"], "unstratified_pooled": b["pooled"],
                            "unstratified_split": f"{b['n_pos']}/{b['n_neg']}",
                            "unstratified_K": b["K"],
                            "difficulty_stratified_i2": s6["i2"],
                            "difficulty_stratified_pooled": s6["pooled"],
                            "difficulty_stratified_split": f"{s6['n_pos']}/{s6['n_neg']}",
                            "difficulty_stratified_K": s6["K"]})
        print(f"[binary] {pat}: base K={b['K']} I2={b['i2']} split={b['n_pos']}/{b['n_neg']} | "
              f"difficulty-stratified K={s6['K'] if s6 else 'n/a'} "
              f"I2={s6['i2'] if s6 else 'n/a'} "
              f"split={(str(s6['n_pos']) + '/' + str(s6['n_neg'])) if s6 else 'n/a'}")
    for name, data in (("a5_task_subsets_binary", a5_rows),
                       ("a6_task_stratified_binary", a6_rows)):
        if not data:
            continue
        with (out_dir / f"{name}.csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(data[0].keys()))
            w.writeheader()
            w.writerows(data)
        print(f"[binary] wrote {out_dir / (name + '.csv')}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default=str(ROOT / "data" / "trajectory_table.csv"))
    ap.add_argument("--only", default="all", help="all | a5a6 | a3 | binary")
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "task_dependence"))
    args = ap.parse_args()

    rows = load_table(Path(args.table))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[suite] loaded {len(rows)} trajectory rows")

    configs = {f"{r['subset']}/{r['model']}" for r in rows}
    task_cfgs = defaultdict(set)
    for r in rows:
        task_cfgs[r["instance_id"]].add(f"{r['subset']}/{r['model']}")
    n_cfg = len(configs)
    subsets = {
        "FULL": None,
        "S90": {t for t, c in task_cfgs.items() if len(c) >= 0.90 * n_cfg},
        "S95": {t for t, c in task_cfgs.items() if len(c) >= 0.95 * n_cfg},
        "S100": {t for t, c in task_cfgs.items() if len(c) == n_cfg},
    }
    print("[A5] task subset sizes: " + ", ".join(
        f"{k}={'all' if v is None else len(v)}" for k, v in subsets.items()))

    # ---- task difficulty strata (leave-one-configuration-out) ----
    # Difficulty must be estimated on tasks the corpus actually covers broadly. The raw
    # instance_id space also contains ~3.3k filename-level variants that appear under a
    # single configuration; including them collapses both tertile cut points onto 0.0 and
    # leaves every configuration with one usable stratum. Restrict to the high-coverage
    # core (the same set A5 calls S90) and rank-split that.
    core = subsets["S90"] or set(task_cfgs)
    task_res = defaultdict(lambda: [0, 0])
    for r in rows:
        if r["instance_id"] not in core:
            continue
        ok = r["resolved"] in ("True", "true", "1")
        task_res[r["instance_id"]][0] += 1 if ok else 0
        task_res[r["instance_id"]][1] += 1
    diff = {t: (a / b if b else 0.0) for t, (a, b) in task_res.items()}
    if diff:
        qs = np.quantile(list(diff.values()), [1 / 3, 2 / 3])
    else:
        qs = [0.33, 0.66]
    strata_map = {t: ("hard" if d <= qs[0] else "medium" if d <= qs[1] else "easy")
                  for t, d in diff.items()}
    _sc = defaultdict(int)
    for v in strata_map.values():
        _sc[v] += 1
    print(f"[A6] difficulty strata over {len(diff)} core tasks, cuts={np.round(qs, 3).tolist()}, sizes={dict(_sc)}")

    if args.only == "binary":
        run_binary(rows, subsets, core, strata_map, out_dir)
        return

    # ---- A5 + A6 ----
    a5_rows, a6_rows = [], []
    for feat in CONTINUOUS:
        base = per_config_effects(rows, feat)
        b = summarise(base)
        if not b:
            continue
        for name, tf in subsets.items():
            m = per_config_effects(rows, feat, task_filter=tf)
            s = summarise(m)
            if s:
                a5_rows.append({"feature": feat, "subset": name, **s})
        strat = per_config_effects(rows, feat, task_filter=core, strata_map=strata_map)
        s6 = summarise(strat)
        _core_rows = [r for r in rows if r["instance_id"] in core]
        g_eff, g_used = van_elteren([float(r[feat]) for r in _core_rows],
                                    [r["resolved"] in ("True", "true", "1") for r in _core_rows],
                                    [r["instance_id"] for r in _core_rows])
        if s6:
            a6_rows.append({"feature": feat,
                            "unstratified_i2": b["i2"], "unstratified_pooled": b["pooled"],
                            "unstratified_split": f"{b['n_pos']}/{b['n_neg']}",
                            "difficulty_stratified_i2": s6["i2"],
                            "difficulty_stratified_pooled": s6["pooled"],
                            "difficulty_stratified_split": f"{s6['n_pos']}/{s6['n_neg']}",
                            "global_task_stratified_effect": round(g_eff, 4) if g_eff is not None else "",
                            "global_task_blocks_used": g_used})
        print(f"[suite] {feat}: base I2={b['i2']} split={b['n_pos']}/{b['n_neg']} | "
              f"difficulty-stratified I2={s6['i2'] if s6 else 'n/a'} "
              f"split={f'{s6[chr(110)+chr(95)+chr(112)+chr(111)+chr(115)]}/{s6[chr(110)+chr(95)+chr(110)+chr(101)+chr(103)]}' if s6 else 'n/a'}")

    if args.only == "a5a6":
        _write_outputs(out_dir, a5_rows, a6_rows, [], subsets)
        return

    # ---- A3: task-blocked bootstrap x sign ----
    rng = np.random.default_rng(RNG_SEED)
    a3_rows = []
    for feat in ["error_rate", "cfg_post_error_motif_ratio", "mean_turns", "test_ratio"]:
        by_cfg = defaultdict(list)
        for r in rows:
            by_cfg[f"{r['subset']}/{r['model']}"].append(r)
        survivors_pos = survivors_neg = fragile = 0
        details = []
        for cfg, rs in by_cfg.items():
            if len(rs) < MIN_TRAJ:
                continue
            try:
                vals = np.array([float(r[feat]) for r in rs])
            except (KeyError, ValueError):
                continue
            outs = np.array([r["resolved"] in ("True", "true", "1") for r in rs])
            if outs.sum() < MIN_RES or (~outs).sum() < MIN_UNRES:
                continue
            obs, _ = rank_biserial(vals[outs], vals[~outs])
            if obs is None:
                continue
            boots = []
            n = len(rs)
            for _ in range(N_BOOT_TASK):
                idx = rng.integers(0, n, n)
                o2, v2 = outs[idx], vals[idx]
                if o2.sum() < 2 or (~o2).sum() < 2:
                    continue
                b, _ = rank_biserial(v2[o2], v2[~o2])
                if b is not None:
                    boots.append(b)
            if len(boots) < 50:
                continue
            lo, hi = np.percentile(boots, [2.5, 97.5])
            robust = (lo > 0) or (hi < 0)
            if robust:
                if obs > 0:
                    survivors_pos += 1
                else:
                    survivors_neg += 1
            else:
                fragile += 1
            details.append({"feature": feat, "config": cfg, "effect": round(obs, 4),
                            "ci_low": round(float(lo), 4), "ci_high": round(float(hi), 4),
                            "task_robust": robust})
        tot = survivors_pos + survivors_neg
        a3_rows.append({"feature": feat, "task_robust_configs": tot, "fragile_configs": fragile,
                        "robust_pos": survivors_pos, "robust_neg": survivors_neg,
                        "robust_minority_share": round(min(survivors_pos, survivors_neg) / tot, 4) if tot else ""})
        print(f"[A3] {feat}: task-robust {tot} (pos {survivors_pos} / neg {survivors_neg}), fragile {fragile}")
        with (out_dir / f"a3_task_robust_{feat}.csv").open("w", newline="") as fh:
            if details:
                w = csv.DictWriter(fh, fieldnames=list(details[0].keys()))
                w.writeheader()
                w.writerows(details)

    _write_outputs(out_dir, a5_rows, a6_rows, a3_rows, subsets)


def _write_outputs(out_dir, a5_rows, a6_rows, a3_rows, subsets):
    for name, data in (("a5_task_subsets", a5_rows), ("a6_task_stratified", a6_rows),
                       ("a3_task_robust_sign", a3_rows)):
        if not data:
            continue
        with (out_dir / f"{name}.csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(data[0].keys()))
            w.writeheader()
            w.writerows(data)
        print(f"[suite] wrote {out_dir / (name + '.csv')}")

    (out_dir / "task_dependence_subsets.json").write_text(json.dumps(
        {k: ("all" if v is None else sorted(v)) for k, v in subsets.items()}, indent=1))


if __name__ == "__main__":
    main()

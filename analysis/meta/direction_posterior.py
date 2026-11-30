#!/usr/bin/env python3
"""Posterior-interval direction splits with hierarchical shrinkage.

A hierarchical model shrinks small, imprecise per-configuration effects toward the pooled
mean before any sign is counted.

Model (conjugate normal-normal, matching the paper's DerSimonian-Laird framework):

    y_m | theta_m ~ N(theta_m, s_m^2)        per-configuration effect and its variance
    theta_m       ~ N(mu, tau^2)             between-configuration true-effect dispersion

tau^2 is estimated by DerSimonian-Laird, mu by inverse-variance weighting under that tau^2,
and each configuration's posterior is then available in closed form. A configuration is
counted directional only when its posterior probability of being positive exceeds 0.95 (or
falls below 0.05).

Also reported: posterior mass outside a region of practical equivalence (+/- delta) for two
deltas, chosen for this analysis and not registered in advance.

Continuous features are run twice, at face value and with variances inflated by a constant
factor (1.37) as a sensitivity setting. The paper's binary-pattern direction splits are the
`face` rows of the summary; its continuous-feature splits come from
rq3_continuous.py.

Usage:
    python3 analysis/meta/direction_posterior.py --effects-dir data/effects --out-dir <dir>
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path

ROOT = Path(os.environ.get("EF_ROOT") or Path(__file__).resolve().parents[2])
ROPE_DELTAS = (0.05, 0.10)          # practical-significance thresholds, chosen here (not preregistered)
POSTERIOR_THRESHOLD = 0.95          # directional only if P(theta>0) > .95 or < .05
CONTINUOUS_VARIANCE_INFLATION = 1.37  # variance inflation factor for the continuous-feature sensitivity setting


def norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def dersimonian_laird(y, s2):
    """Return (mu, tau2) under the standard DL random-effects estimator."""
    w = [1.0 / v if v > 0 else 0.0 for v in s2]
    sw = sum(w)
    if sw <= 0:
        return 0.0, 0.0
    mu_fixed = sum(wi * yi for wi, yi in zip(w, y)) / sw
    Q = sum(wi * (yi - mu_fixed) ** 2 for wi, yi in zip(w, y))
    k = len(y)
    sw2 = sum(wi * wi for wi in w)
    denom = sw - (sw2 / sw) if sw > 0 else 0.0
    tau2 = max(0.0, (Q - (k - 1)) / denom) if denom > 0 else 0.0
    w2 = [1.0 / (v + tau2) if (v + tau2) > 0 else 0.0 for v in s2]
    sw_re = sum(w2)
    mu = sum(wi * yi for wi, yi in zip(w2, y)) / sw_re if sw_re > 0 else mu_fixed
    return mu, tau2


def analyse(path: Path, inflation: float):
    rows = list(csv.DictReader(path.open()))
    y = [float(r["effect"]) for r in rows]
    s2 = [float(r["variance"]) * inflation for r in rows]
    mu, tau2 = dersimonian_laird(y, s2)

    out = []
    for r, yi, vi in zip(rows, y, s2):
        if tau2 > 0:
            prec = 1.0 / vi + 1.0 / tau2
            post_mean = (yi / vi + mu / tau2) / prec
            post_var = 1.0 / prec
        else:  # complete pooling: every configuration shrinks to mu, whose variance is Var(mu-hat)
            inv = sum(1.0 / v for v in s2 if v > 0)
            post_mean, post_var = mu, (1.0 / inv if inv > 0 else vi)
        sd = math.sqrt(post_var) if post_var > 0 else 1e-12
        p_pos = 1.0 - norm_cdf((0.0 - post_mean) / sd)
        rope = {}
        for d in ROPE_DELTAS:
            p_above = 1.0 - norm_cdf((d - post_mean) / sd)
            p_below = norm_cdf((-d - post_mean) / sd)
            rope[d] = (p_above, p_below)
        out.append({
            "model_key": r["model_key"], "framework": r["framework"], "llm_family": r["llm_family"],
            "raw_effect": yi, "post_mean": post_mean, "post_sd": sd, "p_positive": p_pos,
            "shrinkage": (abs(yi) - abs(post_mean)) / abs(yi) if yi else 0.0,
            **{f"p_above_{d}": rope[d][0] for d in ROPE_DELTAS},
            **{f"p_below_{d}": rope[d][1] for d in ROPE_DELTAS},
        })

    n_pos = sum(1 for o in out if o["p_positive"] > POSTERIOR_THRESHOLD)
    n_neg = sum(1 for o in out if o["p_positive"] < 1 - POSTERIOR_THRESHOLD)
    summary = {
        "K": len(out), "mu": mu, "tau2": tau2, "tau": math.sqrt(tau2),
        "n_pos_sign": n_pos, "n_neg_sign": n_neg, "n_no_direction": len(out) - n_pos - n_neg,
        "minority_share_sign": (min(n_pos, n_neg) / (n_pos + n_neg)) if (n_pos + n_neg) else 0.0,
        "median_shrinkage": sorted(o["shrinkage"] for o in out)[len(out) // 2] if out else 0.0,
    }
    for d in ROPE_DELTAS:
        a = sum(1 for o in out if o[f"p_above_{d}"] > POSTERIOR_THRESHOLD)
        b = sum(1 for o in out if o[f"p_below_{d}"] > POSTERIOR_THRESHOLD)
        summary[f"n_pos_rope_{d}"] = a
        summary[f"n_neg_rope_{d}"] = b
        summary[f"minority_share_rope_{d}"] = (min(a, b) / (a + b)) if (a + b) else 0.0
    return summary, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--effects-dir", default=str(ROOT / "data" / "effects"))
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "rq2"))
    args = ap.parse_args()

    eff_dir = Path(args.effects_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not eff_dir.exists():
        raise SystemExit(f"effects directory not found: {eff_dir}")

    all_summaries = []
    per_config_rows = []
    for path in sorted(eff_dir.glob("*.csv")):
        name = path.stem  # rq2_P6_low_late_entropy / rq3_mean_turns
        is_continuous = name.startswith("rq3_")
        for label, infl in (("face", 1.0),
                            (("inflated" if is_continuous else "face_dup"),
                             CONTINUOUS_VARIANCE_INFLATION if is_continuous else 1.0)):
            if label == "face_dup":
                continue
            s, rows = analyse(path, infl)
            s["feature"] = name
            s["variance_setting"] = label
            all_summaries.append(s)
            if label == "face":
                for r in rows:
                    r["feature"] = name
                    per_config_rows.append(r)

    sum_csv = out_dir / "direction_posterior_summary.csv"
    fields = ["feature", "variance_setting", "K", "mu", "tau2", "tau", "n_pos_sign", "n_neg_sign",
              "n_no_direction", "minority_share_sign", "median_shrinkage"] + \
             [f"{k}_{d}" for d in ROPE_DELTAS for k in ("n_pos_rope", "n_neg_rope", "minority_share_rope")]
    with sum_csv.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for s in all_summaries:
            w.writerow(s)

    cfg_csv = out_dir / "direction_posterior_per_config.csv"
    with cfg_csv.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(per_config_rows[0].keys()))
        w.writeheader()
        w.writerows(per_config_rows)

    md = ["# A9 — posterior-interval direction splits (hierarchical shrinkage)", "",
          "Posterior-interval direction splits. A configuration counts as "
          f"directional only when its posterior P(effect > 0) exceeds {POSTERIOR_THRESHOLD} "
          f"(or falls below {1 - POSTERIOR_THRESHOLD:.2f}); the ROPE columns additionally require "
          f"the effect to clear a practical threshold of ±{ROPE_DELTAS[0]} or ±{ROPE_DELTAS[1]}.",
          "", "Continuous (rq3) features are also reported with variances inflated by "
          f"{CONTINUOUS_VARIANCE_INFLATION} as a sensitivity setting.", "",
          "| feature | variance | K | tau | n₊ | n₋ | no direction | minority share | "
          f"n₊/n₋ ROPE {ROPE_DELTAS[0]} | minority (ROPE) | median shrinkage |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in sorted(all_summaries, key=lambda x: (x["feature"], x["variance_setting"])):
        d = ROPE_DELTAS[0]
        md.append(
            f"| `{s['feature']}` | {s['variance_setting']} | {s['K']} | {s['tau']:.4f} | "
            f"{s['n_pos_sign']} | {s['n_neg_sign']} | {s['n_no_direction']} | "
            f"{s['minority_share_sign']:.1%} | {s[f'n_pos_rope_{d}']}/{s[f'n_neg_rope_{d}']} | "
            f"{s[f'minority_share_rope_{d}']:.1%} | {s['median_shrinkage']:.1%} |")
    (out_dir / "direction_posterior.md").write_text("\n".join(md) + "\n")

    print(f"[a9] {len(all_summaries)} feature x variance-setting rows")
    print(f"[a9] wrote {sum_csv}, {cfg_csv}, {out_dir / 'direction_posterior.md'}")


if __name__ == "__main__":
    main()

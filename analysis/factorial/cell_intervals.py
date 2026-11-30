#!/usr/bin/env python3
"""Uncertainty on the controlled factorial's cells, and interaction contrasts.

Each of the 20 cells is 40 tasks x 3 replicates = 120 runs, and those runs are not
independent: the same 40 tasks recur in every replicate and in every cell. Three
estimators are reported per cell:

  se_wald        Binomial Wald SE on 120 runs. Treats the runs as independent, so it
                 understates; kept only for comparison.
  se_replicate   sd over the 3 replicate-level rates / sqrt(3), with a t(2) interval.
                 Unbiased for replicate-to-replicate variation but with 2 degrees of freedom.
  se_task        sd over the 40 per-task means / sqrt(40), with 39 df. Tasks are the
                 independent sampling unit. For a zero-success cell, Table 11 uses a
                 one-sided 97.5% Clopper-Pearson upper limit based on the number of tasks.

The framework-by-model crossover is tested as interaction contrasts using the paired
structure: the same 40 tasks appear in all four cells of a 2x2, so each contrast is
computed per task and its SE is sd/sqrt(40).

Inputs:  data/factorial/run_outcomes_normalized.csv (replicate, framework, model, task, resolved) - 2,400 runs,
         normalized scoring convention.
Outputs: results/factorial/cell_intervals.csv  (one row per cell)
         results/factorial/interactions.csv    (one row per 2x2 contrast)

Usage:
    python3 analysis/factorial/cell_intervals.py
"""
from __future__ import annotations
import csv, itertools, math, os, statistics as st
from collections import defaultdict
from pathlib import Path

ROOT = Path(os.environ.get("EF_ROOT") or Path(__file__).resolve().parents[2])
SRC = ROOT / "data/factorial/run_outcomes_normalized.csv"
OUT_CELLS = ROOT / "results/factorial/cell_intervals.csv"
OUT_INT = ROOT / "results/factorial/interactions.csv"

SHORT = {
    "Qwen_Qwen3-30B-A3B-Instruct-2507": "Qwen3-30B",
    "Qwen_Qwen3-32B": "Qwen3-32B",
    "mistralai_Devstral-Small-2507": "Devstral",
    "openai_gpt-oss-120b": "gpt-oss-120b",
    "zai-org_GLM-4.5-Air": "GLM-4.5-Air",
}
T975_DF2 = 4.3027      # two-sided 95% t quantile, 2 df
T975_DF39 = 2.0227     # two-sided 95% t quantile, 39 df


def load():
    """runs[(framework, model)][task][replicate] = 0/1"""
    runs = defaultdict(lambda: defaultdict(dict))
    for r in csv.DictReader(open(SRC)):
        runs[(r["framework"], SHORT[r["model"]])][r["task"]][r["replicate"]] = int(r["resolved"])
    return runs


def cell_stats(cell):
    tasks = sorted(cell)
    reps = sorted({rep for t in cell for rep in cell[t]})
    all_runs = [cell[t][rep] for t in tasks for rep in reps if rep in cell[t]]
    n = len(all_runs)
    p = st.fmean(all_runs)

    rep_rates = [st.fmean([cell[t][rep] for t in tasks if rep in cell[t]]) for rep in reps]
    task_means = [st.fmean(cell[t].values()) for t in tasks]

    se_wald = math.sqrt(max(p * (1 - p), 1e-12) / n)
    se_rep = st.stdev(rep_rates) / math.sqrt(len(rep_rates)) if len(rep_rates) > 1 else float("nan")
    se_task = st.stdev(task_means) / math.sqrt(len(task_means))
    return dict(n_runs=n, n_tasks=len(tasks), n_replicates=len(reps), rate=p,
                rep_rates=rep_rates, task_means=task_means,
                se_wald=se_wald, se_replicate=se_rep, se_task=se_task)


def main() -> None:
    runs = load()
    frameworks = sorted({fw for fw, _ in runs})
    models = sorted({m for _, m in runs})
    stats = {k: cell_stats(v) for k, v in runs.items()}

    rows = []
    for fw in frameworks:
        for m in models:
            s = stats[(fw, m)]
            pct = lambda x: round(100.0 * x, 1)
            task_upper = s["rate"] + T975_DF39 * s["se_task"]
            if s["rate"] == 0.0:
                # With zero successes, (1 - upper)**n_tasks = 0.025.
                task_upper = 1.0 - 0.025 ** (1.0 / s["n_tasks"])
            rows.append(dict(
                framework=fw, model=m, n_runs=s["n_runs"], n_tasks=s["n_tasks"],
                resolved_pct=pct(s["rate"]),
                replicate_rates_pct="/".join(f"{100*r:.1f}" for r in s["rep_rates"]),
                se_wald_pp=pct(s["se_wald"]),
                se_replicate_pp=pct(s["se_replicate"]),
                se_task_pp=pct(s["se_task"]),
                ci_task_lo=pct(max(0.0, s["rate"] - T975_DF39 * s["se_task"])),
                ci_task_hi=pct(task_upper),
                ci_rep_lo=pct(max(0.0, s["rate"] - T975_DF2 * s["se_replicate"])),
                ci_rep_hi=pct(s["rate"] + T975_DF2 * s["se_replicate"]),
                floor_cell=s["rate"] < 0.10))
    with open(OUT_CELLS, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    # ---- per-model framework gaps, task-paired ----
    print("Per-model best-vs-runner-up framework gap (task-paired SE, 39 df):")
    print(f"{'model':14s}{'best':>16s}{'rate':>7s}{'runner-up':>16s}{'rate':>7s}{'gap pp':>8s}{'gap/SE':>8s}")
    for m in models:
        order = sorted(frameworks, key=lambda fw: -stats[(fw, m)]["rate"])
        a, b = order[0], order[1]
        tasks = sorted(runs[(a, m)])
        d = [st.fmean(runs[(a, m)][t].values()) - st.fmean(runs[(b, m)][t].values()) for t in tasks]
        gap = st.fmean(d) * 100
        se = st.stdev(d) / math.sqrt(len(d)) * 100
        print(f"{m:14s}{a:>16s}{100*stats[(a,m)]['rate']:>7.1f}{b:>16s}"
              f"{100*stats[(b,m)]['rate']:>7.1f}{gap:>8.1f}{gap/se if se else float('nan'):>8.2f}")

    # ---- interaction contrasts: (A-B | m1) - (A-B | m2), task-paired ----
    inter = []
    for (a, b) in itertools.combinations(frameworks, 2):
        for (m1, m2) in itertools.combinations(models, 2):
            tasks = sorted(set(runs[(a, m1)]) & set(runs[(b, m1)]) & set(runs[(a, m2)]) & set(runs[(b, m2)]))
            per = []
            for t in tasks:
                g1 = st.fmean(runs[(a, m1)][t].values()) - st.fmean(runs[(b, m1)][t].values())
                g2 = st.fmean(runs[(a, m2)][t].values()) - st.fmean(runs[(b, m2)][t].values())
                per.append(g1 - g2)
            est = st.fmean(per) * 100
            se = st.stdev(per) / math.sqrt(len(per)) * 100
            g1m = (stats[(a, m1)]["rate"] - stats[(b, m1)]["rate"]) * 100
            g2m = (stats[(a, m2)]["rate"] - stats[(b, m2)]["rate"]) * 100
            inter.append(dict(fw_a=a, fw_b=b, model_1=m1, model_2=m2,
                              gap_model_1_pp=round(g1m, 1), gap_model_2_pp=round(g2m, 1),
                              # A framework difference of exactly zero is a tie, not a reversal; a
                              # reversal requires strictly opposite signs in the two models.
                              sign_reversal=(g1m != 0.0 and g2m != 0.0
                                             and (g1m > 0) != (g2m > 0)),
                              interaction_pp=round(est, 1), se_pp=round(se, 2),
                              t_stat=round(est / se, 2) if se else None,
                              n_tasks=len(tasks)))
    inter.sort(key=lambda r: -abs(r["t_stat"] or 0))
    with open(OUT_INT, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(inter[0])); w.writeheader(); w.writerows(inter)

    rev = [r for r in inter if r["sign_reversal"]]
    sig = [r for r in rev if abs(r["t_stat"] or 0) > T975_DF39]
    # Bonferroni over every contrast in the grid
    n_all = len(inter)
    crit = 3.6215  # two-sided Student t, 39 df, at alpha = 0.05/60
    sig_bonf = [r for r in rev if abs(r["t_stat"] or 0) > crit]
    print(f"\ninteraction contrasts: {n_all} total, {len(rev)} with a sign reversal")
    print(f"  of the reversals, {len(sig)} exceed t(39) = {T975_DF39} and "
          f"{len(sig_bonf)} exceed t(39) = {crit} (Bonferroni over all 60 contrasts in the grid)")
    top = rev[0]
    print(f"  largest: {top['fw_a']} - {top['fw_b']}, {top['gap_model_1_pp']:+.1f} for "
          f"{top['model_1']} vs {top['gap_model_2_pp']:+.1f} for {top['model_2']}; "
          f"interaction {top['interaction_pp']:+.1f} pp, SE {top['se_pp']}, t = {top['t_stat']}")
    floors = [r["framework"] + "/" + r["model"] for r in rows if r["floor_cell"]]
    print(f"\nfloor cells (< 10%): {floors}")
    print(f"\nmax se_task {max(r['se_task_pp'] for r in rows)} pp; "
          f"max se_replicate {max(r['se_replicate_pp'] for r in rows)} pp; "
          f"max se_wald {max(r['se_wald_pp'] for r in rows)} pp")
    print(f"wrote {OUT_CELLS.relative_to(ROOT)} and {OUT_INT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Direct transfer of single-feature decision rules between configurations.

For each feature and each ordered pair of configurations (A, B):
  1. fit the decision rule on A --- the threshold t and the direction that maximise balanced
     accuracy for predicting `resolved` from the feature alone, scanning A's own quantiles;
  2. apply A's rule unchanged to B and score its balanced accuracy there;
  3. compare against chance (0.5) and the in-sample score of the rule fitted on B.
     The latter is evaluated on the same data used to select its threshold.

Balanced accuracy makes configurations with different resolution rates comparable, with 0.5
as chance. Pairs need at least 30 resolved and 30 unresolved trajectories on both sides.
Reported per feature: the median transferred accuracy over all pairs, the median over the
pairs where the import beats chance, the share of pairs where the imported rule is no better
than chance, the share where it is worse than chance, and the median gap to B's in-sample score.

Input: data/trajectories/trajectory_cfg_metrics.csv (per trajectory).
Output: results/transfer/rule_transfer.csv.

Population. The CFG metrics file is written before the record filter of the inclusion chain
and carries a few configurations outside the analysed corpus. The population is therefore
intersected with the analysed corpus, read from data/configurations/model_features.csv, before pairs
are formed.
"""
from __future__ import annotations
import csv, os, random, statistics as st
from pathlib import Path

ROOT = Path(os.environ.get("EF_ROOT") or Path(__file__).resolve().parents[2])
SRC = ROOT / "data/trajectories/trajectory_cfg_metrics.csv"
CORPUS = ROOT / "data/configurations/model_features.csv"
OUT = ROOT / "results/transfer/rule_transfer.csv"
FEATURES = ["turns", "error_rate", "cascade_rate", "repetition_rate", "motif_entropy",
            "transition_entropy", "self_loop_rate", "revisit_rate", "backtrack_rate",
            "post_error_motif_ratio"]
MIN_PER_CLASS = 30
MAX_PAIRS = 4000          # sampled without replacement for runtime; seeded
GRID = 40                 # candidate thresholds per configuration

def balanced_acc(vals, labels, t, direction):
    """direction=-1: predict resolved when value <= t; +1: when value >= t."""
    tp = fn = tn = fp = 0
    for v, y in zip(vals, labels):
        pred = (v <= t) if direction < 0 else (v >= t)
        if y and pred: tp += 1
        elif y and not pred: fn += 1
        elif not y and not pred: tn += 1
        else: fp += 1
    if tp+fn == 0 or tn+fp == 0: return 0.5
    return 0.5*(tp/(tp+fn) + tn/(tn+fp))

def fit_rule(vals, labels):
    lo, hi = min(vals), max(vals)
    if hi <= lo: return None
    cand = sorted(set(st.quantiles(vals, n=GRID))) or [(lo+hi)/2]
    best = None
    for t in cand:
        for d in (-1, +1):
            a = balanced_acc(vals, labels, t, d)
            if best is None or a > best[0]: best = (a, t, d)
    return best

def main():
    by_cfg = {}
    for r in csv.DictReader(open(SRC)):
        key = r["subset"] + "/" + r["model_name"]
        y = str(r["resolved"]).strip().lower() in ("true", "1", "yes")
        rec = by_cfg.setdefault(key, {"y": [], "f": {f: [] for f in FEATURES}})
        rec["y"].append(y)
        for f in FEATURES:
            try: rec["f"][f].append(float(r[f]))
            except (ValueError, KeyError): rec["f"][f].append(float("nan"))
    corpus = {r["subset"] + "/" + r["model_name"] for r in csv.DictReader(open(CORPUS))}
    cfgs = [k for k, v in by_cfg.items()
            if k in corpus
            and sum(v["y"]) >= MIN_PER_CLASS and len(v["y"])-sum(v["y"]) >= MIN_PER_CLASS]
    outside = sorted(k for k, v in by_cfg.items() if k not in corpus
                     and sum(v["y"]) >= MIN_PER_CLASS and len(v["y"])-sum(v["y"]) >= MIN_PER_CLASS)
    print(f"configurations in the CFG file: {len(by_cfg)}; in the analysed corpus: "
          f"{len(set(by_cfg) & corpus)}; usable after the per-class minimum: {len(cfgs)}")
    if outside:
        print(f"excluded although they pass the minimum (not in the analysed corpus): {outside}")
    print(f"ordered pairs available: {len(cfgs)*(len(cfgs)-1)}")
    rng = random.Random(11)
    pairs = [(a, b) for i, a in enumerate(cfgs) for b in cfgs if a != b]
    if len(pairs) > MAX_PAIRS: pairs = rng.sample(pairs, MAX_PAIRS)
    rows = []
    for f in FEATURES:
        transferred, ceilings, gaps = [], [], []
        rules = {}
        for a, b in pairs:
            va, ya = by_cfg[a]["f"][f], by_cfg[a]["y"]
            vb, yb = by_cfg[b]["f"][f], by_cfg[b]["y"]
            if any(v != v for v in va[:5]+vb[:5]): continue
            for key, values, labels in ((a, va, ya), (b, vb, yb)):
                if key not in rules:
                    rules[key] = fit_rule(values, labels)
            ra, rb = rules[a], rules[b]
            if not ra or not rb: continue
            acc = balanced_acc(vb, yb, ra[1], ra[2])
            transferred.append(acc); ceilings.append(rb[0]); gaps.append(rb[0]-acc)
        if not transferred: continue
        n = len(transferred)
        helps = [x for x in transferred if x > 0.5]
        rows.append(dict(feature=f, pairs=n,
                         median_transferred=round(st.median(transferred), 4),
                         median_when_above_chance=round(st.median(helps), 4) if helps else "",
                         share_above_chance=round(len(helps)/n, 3),
                         share_no_better_than_chance=round(sum(1 for x in transferred if x <= 0.5)/n, 3),
                         share_worse_than_chance=round(sum(1 for x in transferred if x < 0.5)/n, 3),
                         median_own_ceiling=round(st.median(ceilings), 4),
                         median_gap_to_ceiling=round(st.median(gaps), 4)))
        print(f"{f:22s} pairs={n:5d}  transferred {rows[-1]['median_transferred']:.3f}  "
              f"<=chance {rows[-1]['share_no_better_than_chance']:.1%}  "
              f"own ceiling {rows[-1]['median_own_ceiling']:.3f}  gap {rows[-1]['median_gap_to_ceiling']:.3f}")
    w = csv.DictWriter(open(OUT, "w"), fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"\nwrote {OUT.name}")

if __name__ == "__main__":
    main()

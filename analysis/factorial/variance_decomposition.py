#!/usr/bin/env python3
"""Controlled factorial: variance decomposition of the balanced 4 x 5 x 40 x 3 grid.

Framework and model are crossed by construction, every cell runs the same 40 SWE-bench
Verified tasks, and task enters as a blocking factor.

Two models are fitted per outcome:

  resolved ~ framework + model + framework:model + (1 | task)
    crossed variational-Bayes mixed model (statsmodels BinomialBayesMixedGLM).

  a fixed-effects two-way ANOVA on replicate-level cell means
    partial eta^2 per term; this is the quantity the paper reports, and it does not
    depend on the mixed model converging.

Outcomes: `resolved` (official FAIL_TO_PASS/PASS_TO_PASS execution), `modifies_existing`
(the diff edits at least one file that existed at the base commit) and `has_patch` (a
non-empty diff was produced).

Scoring convention (`--patches`): `raw` scores every cell from the harness report of the
prediction exactly as submitted; `normalized` uses a cell's `.normalized` report where one
exists. The two conventions are never mixed within a cell.

Usage:
    python3 analysis/factorial/variance_decomposition.py --inventory <cell_inventory.csv> --eval-dir <reports> \\
        --manifest <task_manifest.json> --patches raw --out-dir <dir>
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd


def load_outcomes(inventory: Path, eval_dir: Path, manifest: Path,
                  patches: str = "normalized") -> pd.DataFrame:
    """One row per (replicate, framework, model, task): has_patch and resolved."""
    tasks = json.loads(manifest.read_text())["instances"]
    rows = []
    convention_used = {"raw": 0, "normalized": 0}
    for r in csv.DictReader(inventory.open()):
        rep, fw, model = r["replicate"], r["framework"], r["model"]
        tag = f"{rep}__{fw}__{model}"
        # predictions recorded for this cell
        pj = inventory.parent / f"{tag}.json"
        have = set()
        if pj.exists():
            try:
                have = set(json.loads(pj.read_text()))
            except Exception:
                have = set()
        # Predictions that edit code which already existed, as opposed to ones consisting
        # only of files the agent created while working. The two are counted separately
        # because a non-empty diff can consist solely of such created files.
        ej = inventory.parent / f"{tag}.modifies_existing.json"
        edits = set()
        if ej.exists():
            try:
                edits = set(json.loads(ej.read_text()))
            except Exception:
                edits = set()
        # official evaluation report, if present
        resolved = set()
        # One convention per cell. The glob below matches a cell's own report and its
        # `.normalized` sibling, and taking both would union two different measurements of
        # the same runs into a number belonging to neither.
        cands = [c for c in eval_dir.glob(f"*{tag}*.json")] + \
                [c for c in eval_dir.glob(f"{tag}/*.json")]
        norm = [c for c in cands if ".normalized" in c.name]
        raw = [c for c in cands if ".normalized" not in c.name]
        if patches == "normalized" and norm:
            cands, used = norm, "normalized"
        else:
            cands, used = raw, "raw"
        if norm:
            convention_used[used] += 1
        for cand in cands:
            try:
                rep_json = json.loads(cand.read_text())
            except Exception:
                continue
            ids = rep_json.get("resolved_ids") or rep_json.get("resolved") or []
            if isinstance(ids, list):
                resolved |= set(ids)
        for t in tasks:
            rows.append({"replicate": rep, "framework": fw, "model": model, "task": t,
                         "has_patch": int(t in have),
                         "modifies_existing": int(t in edits),
                         "resolved": int(t in resolved)})
    if convention_used["raw"] or convention_used["normalized"]:
        print(f"[e1] cells with a re-scored report: "
              f"{convention_used['normalized']} scored normalized, "
              f"{convention_used['raw']} scored raw")
    return pd.DataFrame(rows)


def anova_cell_means(df: pd.DataFrame, outcome: str) -> dict:
    """Two-way fixed-effects ANOVA on cell means; partial eta^2 per term."""
    import statsmodels.api as sm
    from statsmodels.formula.api import ols

    cell = (df.groupby(["framework", "model", "replicate"])[outcome]
              .mean().reset_index(name="y"))
    m = ols("y ~ C(framework) + C(model) + C(framework):C(model)", data=cell).fit()
    tbl = sm.stats.anova_lm(m, typ=2)
    ss_resid = float(tbl.loc["Residual", "sum_sq"])
    out = {}
    for term in [t for t in tbl.index if t != "Residual"]:
        ss = float(tbl.loc[term, "sum_sq"])
        out[term] = {"sum_sq": round(ss, 5),
                     "partial_eta2": round(ss / (ss + ss_resid), 4),
                     "F": round(float(tbl.loc[term, "F"]), 3),
                     "p": float(tbl.loc[term, "PR(>F)"])}
    out["_residual_sum_sq"] = round(ss_resid, 5)
    out["_n_cells"] = int(len(cell))
    return out


def mixed_model(df: pd.DataFrame, outcome: str) -> dict:
    """resolved ~ framework + model + framework:model + (1|task), crossed via VB."""
    from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM

    d = df.copy()
    d["y"] = d[outcome].astype(int)
    vc = {"task": "0 + C(task)"}
    try:
        res = BinomialBayesMixedGLM.from_formula(
            "y ~ C(framework) * C(model)", vc, d).fit_vb(verbose=False,
                                                         minim_opts={"maxiter": 4000})
    except Exception as exc:  # noqa: BLE001 - the failure is returned in the output
        return {"error": f"{type(exc).__name__}: {exc}"}
    vcp = dict(zip(res.model.vcp_names, np.asarray(res.vcp_mean)))
    fe = dict(zip(res.model.exog_names, np.asarray(res.fe_mean)))
    fw_terms = [v for k, v in fe.items() if k.startswith("C(framework)") and ":" not in k]
    md_terms = [v for k, v in fe.items() if k.startswith("C(model)") and ":" not in k]
    ix_terms = [v for k, v in fe.items() if ":" in k]
    return {
        "sd_task_intercept": round(float(np.exp(vcp.get("task", np.nan))), 4),
        "framework_effect_spread": round(float(np.std(fw_terms)), 4) if fw_terms else None,
        "model_effect_spread": round(float(np.std(md_terms)), 4) if md_terms else None,
        "interaction_spread": round(float(np.std(ix_terms)), 4) if ix_terms else None,
        "n_rows": int(len(d)),
    }


def main():
    ap = argparse.ArgumentParser()
    root = Path(os.environ.get("EF_ROOT", "."))
    ap.add_argument("--inventory", default=str(root / "data/factorial/cell_inventory.csv"))
    ap.add_argument("--eval-dir", default=str(root / "data/factorial/harness_reports"))
    ap.add_argument("--manifest", default=str(root / "data/factorial/task_manifest.json"))
    ap.add_argument("--out-dir", default=str(root / "results/factorial"))
    ap.add_argument("--patches", choices=("normalized", "raw"), default="normalized",
                    help="which convention to score cells that have both")
    args = ap.parse_args()

    df = load_outcomes(Path(args.inventory), Path(args.eval_dir), Path(args.manifest),
                       patches=args.patches)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "run_outcomes.csv", index=False)
    print(f"[e1] {len(df)} rows | frameworks={df.framework.nunique()} "
          f"models={df.model.nunique()} tasks={df.task.nunique()} reps={df.replicate.nunique()}")

    results = {}
    for outcome in ("resolved", "modifies_existing", "has_patch"):
        if df[outcome].sum() == 0:
            print(f"[e1] {outcome}: all zero, skipped")
            continue
        results[outcome] = {"anova_cell_means": anova_cell_means(df, outcome),
                            "mixed_model": mixed_model(df, outcome)}
        a = results[outcome]["anova_cell_means"]
        print(f"\n[e1] === {outcome} ===")
        for term, v in a.items():
            if term.startswith("_"):
                continue
            print(f"      {term:34s} partial_eta2={v['partial_eta2']:.4f} "
                  f"F={v['F']:.2f} p={v['p']:.3g}")

    (out_dir / "variance_decomposition.json").write_text(json.dumps(results, indent=1))
    print(f"\n[e1] wrote {out_dir / 'variance_decomposition.json'}")


if __name__ == "__main__":
    main()

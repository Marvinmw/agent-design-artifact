"""Recompute the paper's main analyses from the included inputs and compare with the included results."""
import csv
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = Path("data")
RESULTS = Path("results")
SCRIPTS = Path("analysis")


def rows(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def require(condition, description):
    if not condition:
        raise SystemExit(f"FAILED: {description}")


def check_csv(actual, expected, *, prefix=''):
    actual_rows = [r for r in rows(actual) if not prefix or r['feature'].startswith(prefix)]
    expected_rows = [r for r in rows(expected) if not prefix or r['feature'].startswith(prefix)]
    require(len(actual_rows) == len(expected_rows), str(expected))
    for observed, reference in zip(actual_rows, expected_rows):
        require(observed.keys() == reference.keys(), str(expected))
        for key, value in observed.items():
            target = reference[key]
            if value == target:
                continue
            try:
                equal = math.isclose(float(value), float(target), rel_tol=1e-10, abs_tol=1e-12)
            except ValueError:
                equal = False
            require(equal, f"{expected.name}: {key} = {value}, expected {target}")
    print(f"PASS {expected.name}: {len(expected_rows)} rows", flush=True)


def run(script, scratch, *args):
    subprocess.run(
        [sys.executable, str(ROOT / SCRIPTS / script), *map(str, args)],
        cwd=scratch, env={**os.environ, "EF_ROOT": str(scratch)}, check=True,
        stdout=subprocess.DEVNULL,
    )


def check_rq1():
    corpus = rows(ROOT / RESULTS / "corpus/dataset_by_type.csv")[-1]
    require([int(corpus[key]) for key in ("trajectories", "models", "frameworks")]
            == [64408, 126, 43], "corpus totals")
    effects = rows(ROOT / RESULTS / "rq1/tracer_variance.csv")
    require(len(effects) == 27 and sum(float(row["eta_squared"]) >= .14 for row in effects) == 25,
            "25 of 27 tracer tests have large effects")
    comparisons = rows(ROOT / RESULTS / "rq1/within_type_comparisons.csv")
    require(len(comparisons) == 54 and sum(r["fw_gt_llm"] == "True" for r in comparisons) == 40,
            "40 of 54 within-type comparisons favor framework variance")
    print("PASS corpus totals and RQ1 headlines from published estimates", flush=True)


def check_binary(reference):
    expected = {row["pattern"]: row for row in rows(reference)}
    require(len(expected) == 7, "seven binary patterns")
    for pattern, row in expected.items():
        effects = rows(ROOT / DATA / "effects" / f"rq2_{pattern}.csv")
        values = np.array([float(r["effect"]) for r in effects])
        weights = 1 / np.array([float(r["variance"]) for r in effects])
        pooled = np.average(values, weights=weights)
        q = np.sum(weights * (values - pooled) ** 2)
        i2 = max(0, (q - len(values) + 1) / q) * 100
        require(len(values) == int(row["n_models"]) and round(i2, 2) == float(row["i2"])
                and round(pooled, 4) == float(row["weighted_mean"]), f"RQ2 {pattern}")
    print("PASS RQ2: K, pooled effects and I² for all seven binary patterns", flush=True)



def check_factorial_anova():
    outcomes = rows(ROOT / DATA / "factorial/run_outcomes_normalized.csv")
    frameworks = sorted({r["framework"] for r in outcomes})
    models = sorted({r["model"] for r in outcomes})
    replicates = sorted({r["replicate"] for r in outcomes})
    grouped = {}
    for row in outcomes:
        key = (row["framework"], row["model"], row["replicate"])
        grouped.setdefault(key, []).append(int(row["resolved"]))
    require(len(outcomes) == 2400 and all(len(v) == 40 for v in grouped.values()),
            "balanced factorial population")
    rates = np.array([[[np.mean(grouped[f, m, r]) for r in replicates]
                       for m in models] for f in frameworks])
    n_frameworks, n_models, n_replicates = rates.shape
    mean = rates.mean()
    by_pair = rates.mean(axis=2)
    by_framework = by_pair.mean(axis=1, keepdims=True)
    by_model = by_pair.mean(axis=0, keepdims=True)
    residual = np.sum((rates - by_pair[:, :, None]) ** 2)
    sums = {
        "C(framework)": n_models * n_replicates * np.sum((by_framework - mean) ** 2),
        "C(model)": n_frameworks * n_replicates * np.sum((by_model - mean) ** 2),
        "C(framework):C(model)": n_replicates * np.sum(
            (by_pair - by_framework - by_model + mean) ** 2),
    }
    reference = json.loads((ROOT / RESULTS / "factorial/variance_decomposition_normalized.json").read_text())
    reference = reference["resolved"]["anova_cell_means"]
    for term, value in sums.items():
        require(round(value / (value + residual), 4) == reference[term]["partial_eta2"],
                f"factorial partial eta squared: {term}")
    print("PASS normalized factorial partial eta squared for framework, model and interaction", flush=True)

def main():
    check_rq1()
    check_factorial_anova()
    with TemporaryDirectory(prefix="paper-artifact-") as directory:
        scratch = Path(directory)
        shutil.copytree(ROOT / DATA, scratch / DATA)
        checks = scratch / RESULTS
        for group in ("rq2", "rq3", "factorial", "transfer"):
            (checks / group).mkdir(parents=True)
        run("meta/direction_posterior.py", scratch,
            "--effects-dir", scratch / DATA / "effects", "--out-dir", checks / "rq2")
        name = "rq2/direction_posterior_summary.csv"
        check_csv(checks / name, ROOT / RESULTS / name, prefix="rq2_")
        check_binary(ROOT / RESULTS / "rq2/patterns.csv")
        run("meta/rq3_continuous.py", scratch)
        run("factorial/cell_intervals.py", scratch)
        run("transfer/rule_transfer.py", scratch)
        for name in ("rq3/features.csv", "factorial/cell_intervals.csv",
                     "factorial/interactions.csv", "transfer/rule_transfer.csv"):
            check_csv(checks / name, ROOT / RESULTS / name)
        name = "rq3/summary.json"
        require(json.loads((checks / name).read_text()) ==
                json.loads((ROOT / RESULTS / name).read_text()), name)
        print("PASS joint RQ2/RQ3 headline summary (including direction counts)", flush=True)


if __name__ == "__main__":
    main()

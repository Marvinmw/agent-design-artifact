#!/usr/bin/env python3
"""RQ3 headline numbers under the imbalance-aware variance, plus Raudenbush pseudo-R^2
for the framework and LLM-family moderators. Writes one CSV and one JSON summary.

Estimator: see imbalance_aware_variance.py (Hanley-McNeil variance with group sizes
recovered per configuration).

Moderator magnitudes: pseudo-R^2 = 1 - tau2_residual/tau2_null, with tau2 by
DerSimonian-Laird under the imbalance-aware variance. The unweighted OLS R^2 and the
analytic-variance I^2 are carried through from data/meta/rq3_analytic_summary.csv for
comparison only.
"""
from __future__ import annotations
import csv, json, math, os
from pathlib import Path
import numpy as np

ROOT = Path(os.environ.get("EF_ROOT") or Path(__file__).resolve().parents[2])
EFF = ROOT / "data/effects"
FEAT = ROOT / "data/configurations/model_features.csv"
RQ3 = ROOT / "data/meta/rq3_analytic_summary.csv"
RQ2SUM = ROOT / "results/rq2/direction_posterior_summary.csv"
OUT_CSV = ROOT / "results/rq3/features.csv"
OUT_JSON = ROOT / "results/rq3/summary.json"
POST, BOUNDARY = 0.95, 90.0

def norm_cdf(z): return 0.5*(1.0+math.erf(z/math.sqrt(2.0)))

def hm_var(r, n1, n2):
    A = min(max((1.0-r)/2.0, 1e-6), 1-1e-6)
    Q1, Q2 = A/(2.0-A), 2.0*A*A/(1.0+A)
    return max(4.0*((A*(1-A)+(n1-1)*(Q1-A*A)+(n2-1)*(Q2-A*A))/(n1*n2)), 1e-12)

def dl(y, v):
    w = 1.0/v; mu_f = float((w*y).sum()/w.sum())
    Q = float((w*(y-mu_f)**2).sum()); k = len(y)
    den = float(w.sum()-(w**2).sum()/w.sum())
    tau2 = max(0.0, (Q-(k-1))/den) if den > 0 else 0.0
    w2 = 1.0/(v+tau2); mu = float((w2*y).sum()/w2.sum())
    i2 = max(0.0, (Q-(k-1))/Q)*100 if Q > 0 else 0.0
    return mu, tau2, i2, mu_f

def posterior_counts(y, v, delta=0.0):
    mu, tau2, _, _ = dl(y, v); pos = neg = 0
    for yi, vi in zip(y, v):
        if tau2 > 0:
            prec = 1.0/vi+1.0/tau2; pm = (yi/vi+mu/tau2)/prec; pv = 1.0/prec
        else:
            pm, pv = mu, 1.0/float((1.0/v).sum())
        sd = math.sqrt(pv) if pv > 0 else 1e-12
        if 1.0-norm_cdf((delta-pm)/sd) > POST: pos += 1
        elif norm_cdf((-delta-pm)/sd) > POST: neg += 1
    return pos, neg, len(y)-pos-neg

def tau2_resid(y, v, labels):
    lv = sorted(set(labels)); idx = {l: i for i, l in enumerate(lv)}
    X = np.zeros((len(y), len(lv)))
    for i, l in enumerate(labels): X[i, idx[l]] = 1.0
    W = np.diag(1.0/v); XtW = X.T@W
    try: beta = np.linalg.solve(XtW@X, XtW@y)
    except np.linalg.LinAlgError: return None
    r = y-X@beta; Q = float(r@W@r); k, p = len(y), int(np.linalg.matrix_rank(X))
    try: tr = float(np.trace(np.linalg.solve(XtW@X, XtW@np.diag(1.0/v)@X)))
    except np.linalg.LinAlgError: return None
    den = float(np.trace(W))-tr
    return max(0.0, (Q-(k-p))/den) if den > 0 else 0.0

def band(i2): return "universal" if i2 < 25 else ("moderate" if i2 < 75 else "config-specific")

def main():
    res = {r["model_name"]: float(r["resolution_rate"]) for r in csv.DictReader(open(FEAT))}
    old = {r["feature"]: r for r in csv.DictReader(open(RQ3))}
    rows_out = []
    for f in sorted(EFF.glob("rq3_*.csv")):
        rows = list(csv.DictReader(open(f)))
        y = np.array([float(r["effect"]) for r in rows]); va = np.array([float(r["variance"]) for r in rows])
        vh = []
        for r_, yi, vi in zip(rows, y, va):
            N = (1-yi*yi)**2/vi+1.0; rate = res[r_["model_key"].split("/", 1)[-1]]
            n1 = max(5, int(round(rate*N))); n2 = max(5, int(round(N))-n1)
            vh.append(hm_var(yi, n1, n2))
        vh = np.array(vh)
        mu, tau2, i2, mu_fixed = dl(y, vh)
        p0 = posterior_counts(y, vh); p5 = posterior_counts(y, vh, 0.05); p10 = posterior_counts(y, vh, 0.10)
        agree = max(p0[0], p0[1])/(p0[0]+p0[1])*100 if p0[0]+p0[1] else float("nan")
        minority = min(p0[0], p0[1])/(p0[0]+p0[1])*100 if p0[0]+p0[1] else float("nan")
        cls = "borderline" if abs(agree-BOUNDARY) < 0.05 else ("stable" if agree >= BOUNDARY else "unstable")
        key = f.stem.replace("rq3_", "")
        t0 = dl(y, vh)[1]
        tf = tau2_resid(y, vh, [r["framework"] for r in rows])
        tl = tau2_resid(y, vh, [r["llm_family"] for r in rows])
        rows_out.append(dict(
            feature=key, K=len(y),
            ebar_fixed=round(mu_fixed, 4), i2=round(i2, 2), band=band(i2), tau2=round(t0, 6),
            pos=p0[0], neg=p0[1], no_direction=p0[2], minority=round(minority, 1),
            agreement=round(agree, 1), direction_class=cls,
            rope05=f"{p5[0]}/{p5[1]}", rope10=f"{p10[0]}/{p10[1]}",
            pseudo_r2_fw=round((1-tf/t0)*100, 1) if t0 > 0 and tf is not None else "",
            pseudo_r2_llm=round((1-tl/t0)*100, 1) if t0 > 0 and tl is not None else "",
            ols_r2_fw=round(float(old[key]["fw_r2"])*100, 1), ols_r2_llm=round(float(old[key]["llm_r2"])*100, 1),
            i2_analytic=round(float(old[key]["i2"]), 2), band_analytic=band(float(old[key]["i2"])),
            ebar_analytic=round(float(old[key]["weighted_mean"]), 4),
        ))
    w = csv.DictWriter(open(OUT_CSV, "w"), fieldnames=list(rows_out[0])); w.writeheader(); w.writerows(rows_out)

    binary = [r for r in csv.DictReader(open(RQ2SUM)) if r["variance_setting"] == "face" and r["feature"].startswith("rq2_")]
    b_dir = sum(int(r["n_pos_sign"])+int(r["n_neg_sign"]) for r in binary)
    b_05 = sum(int(r["n_pos_rope_0.05"])+int(r["n_neg_rope_0.05"]) for r in binary)
    b_10 = sum(int(r["n_pos_rope_0.1"])+int(r["n_neg_rope_0.1"]) for r in binary)
    c_dir = sum(r["pos"]+r["neg"] for r in rows_out)
    c_05 = sum(sum(map(int, r["rope05"].split("/"))) for r in rows_out)
    c_10 = sum(sum(map(int, r["rope10"].split("/"))) for r in rows_out)
    b_stable = [r["feature"] for r in binary if (max(int(r["n_pos_sign"]), int(r["n_neg_sign"]))/max(1, int(r["n_pos_sign"])+int(r["n_neg_sign"]))*100) >= BOUNDARY]
    summary = dict(
        continuous_config_specific=sum(1 for r in rows_out if r["i2"] >= 75),
        continuous_moderate=sum(1 for r in rows_out if 25 <= r["i2"] < 75),
        continuous_universal=sum(1 for r in rows_out if r["i2"] < 25),
        band_changes=[(r["feature"], r["band_analytic"], r["band"]) for r in rows_out if r["band"] != r["band_analytic"]],
        continuous_stable=sum(1 for r in rows_out if r["direction_class"] == "stable"),
        continuous_unstable=sum(1 for r in rows_out if r["direction_class"] == "unstable"),
        continuous_borderline=[r["feature"] for r in rows_out if r["direction_class"] == "borderline"],
        binary_stable=len(b_stable), binary_unstable=len(binary)-len(b_stable),
        no_direction_majority_continuous=[r["feature"] for r in rows_out if r["no_direction"] > r["K"]/2],
        minority_ge20_continuous=[r["feature"] for r in rows_out if r["minority"] != "" and float(r["minority"]) >= 20],
        directional_total_delta0=c_dir+b_dir, directional_total_delta05=c_05+b_05, directional_total_delta10=c_10+b_10,
        i2_range_shape_group=[min(r["i2"] for r in rows_out if r["feature"] in
            ("mean_turns","cfg_revisit_rate","cfg_transition_entropy","cfg_backtrack_rate","cfg_motif_entropy","cfg_self_loop_rate")),
            max(r["i2"] for r in rows_out if r["feature"] in
            ("mean_turns","cfg_revisit_rate","cfg_transition_entropy","cfg_backtrack_rate","cfg_motif_entropy","cfg_self_loop_rate"))],
    )
    json.dump(summary, open(OUT_JSON, "w"), indent=1)
    print(json.dumps(summary, indent=1))
    print(f"\nwrote {OUT_CSV.name} and {OUT_JSON.name}")

if __name__ == "__main__":
    main()

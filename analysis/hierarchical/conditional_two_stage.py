#!/usr/bin/env python3
"""Conditional hierarchical model: task-stratified conditional logit, then a hierarchy
over the correlated per-configuration slope estimates.

STAGE 1 - task-stratified conditional logit.
    logit P(resolved) = alpha_task + a_config + beta_config * z(feature)
Conditioning on the number of successes within a task removes `alpha_task` exactly. The
stratum is the task pooled across configurations (each (configuration, task) cell holds one
trajectory). The design carries one slope column per configuration plus C-1 configuration
intercepts. The fit is done with BFGS on the analytic score; the Hessian is taken from the
model and pseudo-inverted, because a few near-separated configurations make the information
matrix singular in some directions. Such configurations are flagged (`separated`,
`no_information`, `no_outcome_variation`) and excluded from stage 2.
Output: the slope vector and the full covariance S of its estimates.

STAGE 2 - hierarchy over correlated estimates.
    beta_hat | beta ~ N(beta, S),   beta_c | mu, tau ~ N(mu, tau^2)
Marginally `beta_hat | mu, tau ~ N(mu*1, S + tau^2 I)`; the two hyperparameters are
integrated on a grid (priors: mu ~ N(0, 1.5^2), tau ~ HalfNormal(1), on the
log-odds-per-pooled-SD scale). Slopes are drawn from their conditional posterior and every
reported proportion is computed within each draw. Direction proportions are reported at a
threshold delta as well as at zero.

Usage:
  python analysis/hierarchical/conditional_two_stage.py --table <trajectory_table.csv> --core-tasks-only \\
      --maxiter 3000 --features mean_turns --out-dir <dir>
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import linalg, optimize, stats

ROOT = Path(os.environ.get("EF_ROOT") or Path(__file__).resolve().parents[2])

CONTINUOUS = ["mean_turns", "error_rate", "test_ratio", "explore_ratio", "modify_ratio",
              "repetition_rate", "cascade_rate", "cfg_motif_entropy", "cfg_transition_entropy",
              "cfg_self_loop_rate", "cfg_revisit_rate", "cfg_backtrack_rate",
              "cfg_post_error_motif_ratio"]

SLOPE_IMPLAUSIBLE = 10.0      # |log-odds per SD| beyond this means separation, not an estimate
SE_IMPLAUSIBLE = 10.0


# ----------------------------------------------------------------------------- stage 1
def stage1(d: pd.DataFrame, feature: str, maxiter: int, gtol: float = 1e-5):
    from statsmodels.discrete.conditional_models import ConditionalLogit

    d = d[["resolved", "config", "instance_id", feature]].dropna().copy()
    sd = d[feature].std()
    if not np.isfinite(sd) or sd == 0:
        return None
    d["z"] = (d[feature] - d[feature].mean()) / sd
    d["y"] = d["resolved"].astype(int)

    # informative strata are recomputed for THIS feature, after its own missingness
    g = d.groupby("instance_id")["y"].agg(["sum", "count"])
    informative = g[(g["sum"] > 0) & (g["sum"] < g["count"])].index
    d = d[d["instance_id"].isin(informative)]
    configs = sorted(d["config"].unique())

    cols = {}
    for c in configs:
        ind = (d["config"] == c).to_numpy()
        cols[f"z[{c}]"] = ind * d["z"].to_numpy()
    for c in configs[1:]:                      # C-1 intercepts; the stratum absorbs the level
        cols[f"cfg[{c}]"] = (d["config"] == c).to_numpy().astype(float)
    X = pd.DataFrame(cols, index=d.index)

    # statsmodels' own fit() calls cov_params() internally and raises when the information
    # matrix is singular, which happens when some configurations are separated. Optimise
    # directly, then take the Hessian from the model and pseudo-invert it, so the singular
    # directions are diagnosed instead of aborting the fit.
    m = ConditionalLogit(d["y"].to_numpy(), X, groups=d["instance_id"].to_numpy())
    t0 = time.time()
    opt = optimize.minimize(lambda q: -m.loglike(q), np.zeros(X.shape[1]),
                            jac=lambda q: -np.asarray(m.score(q)), method="BFGS",
                            options={"maxiter": maxiter, "gtol": gtol})
    elapsed = time.time() - t0
    params = np.asarray(opt.x, dtype=float)
    H = np.asarray(m.hessian(params), dtype=float)
    information = -0.5 * (H + H.T)
    evals = np.linalg.eigvalsh(information)
    cov = linalg.pinvh(information)

    k = len(configs)
    beta, S = params[:k], cov[:k, :k]
    se = np.sqrt(np.clip(np.diag(S), 0, None))

    per_config = d.groupby("config").agg(rows=("y", "size"), resolved=("y", "sum"),
                                         z_sd=("z", "std"))
    per_config = per_config.reindex(configs)
    diag = pd.DataFrame({
        "config": configs,
        "slope": beta,
        "se": se,
        "rows": per_config["rows"].to_numpy(),
        "resolved": per_config["resolved"].to_numpy(),
        "unresolved": (per_config["rows"] - per_config["resolved"]).to_numpy(),
        "z_sd_within": per_config["z_sd"].to_numpy(),
    })
    # identification flags; flagged configurations are reported and excluded from stage 2
    diag["flag"] = ""
    diag.loc[~np.isfinite(diag["slope"]) | (diag["slope"].abs() > SLOPE_IMPLAUSIBLE), "flag"] = "separated"
    diag.loc[(~np.isfinite(diag["se"]) | (diag["se"] > SE_IMPLAUSIBLE)) & (diag["flag"] == ""), "flag"] = "no_information"
    diag.loc[(diag["resolved"] == 0) | (diag["unresolved"] == 0), "flag"] = "no_outcome_variation"

    info = {
        "feature": feature,
        "rows": int(len(d)),
        "strata": int(d["instance_id"].nunique()),
        "strata_dropped_invariant": int(len(g) - len(informative)),
        "configs": k,
        "configs_flagged": int((diag["flag"] != "").sum()),
        "fit_seconds": round(elapsed, 1),
        "optimiser_success": bool(opt.success),
        "optimiser_iterations": int(opt.nit),
        "grad_max_abs": float(np.abs(opt.jac).max()),
        "information_eig_min": float(evals.min()),
        "information_eig_max": float(evals.max()),
        "flat_directions": int((evals < 1e-8).sum()),
    }
    return beta, S, diag, info


# ----------------------------------------------------------------------------- stage 2
def stage2(beta: np.ndarray, S: np.ndarray, *, mu_prior_sd=1.5, tau_prior_sd=1.0,
           n_draws=4000, deltas=(0.0, 0.1), seed=20260921):
    """Integrate mu, tau on a grid; draw the slope vector; summarise inside each draw."""
    rng = np.random.default_rng(seed)
    C = len(beta)
    one = np.ones(C)
    S = 0.5 * (S + S.T)                                   # symmetrise against round-off
    # A pseudo-inverted information matrix can carry small negative eigenvalues; project S onto
    # the PSD cone so that S + tau^2 I is factorable for every tau on the grid.
    ev_S, U = np.linalg.eigh(S)
    n_neg = int((ev_S < 0).sum())
    S = (U * np.clip(ev_S, 0.0, None)) @ U.T
    S = 0.5 * (S + S.T)

    mus = np.linspace(-3.0, 3.0, 121)
    taus = np.linspace(1e-3, 3.0, 150)
    logpost = np.full((len(mus), len(taus)), -np.inf)
    chol_cache = {}
    for j, tau in enumerate(taus):
        V = S + (tau ** 2) * np.eye(C)
        try:
            cf = linalg.cho_factor(V, lower=True)
            logdet = 2.0 * np.sum(np.log(np.diag(cf[0])))
            solve = lambda r: linalg.cho_solve(cf, r)
        except linalg.LinAlgError:
            sign, logdet = np.linalg.slogdet(V)
            if sign <= 0:
                continue
            solve = lambda r: linalg.pinvh(V) @ r
        for i, mu in enumerate(mus):
            r = beta - mu * one
            quad = float(r @ solve(r))
            lp = -0.5 * (quad + logdet)
            lp += stats.norm.logpdf(mu, 0.0, mu_prior_sd)
            lp += stats.halfnorm.logpdf(tau, 0.0, tau_prior_sd)
            logpost[i, j] = lp if np.isfinite(lp) else -np.inf
    if not np.isfinite(logpost).any():
        raise ValueError("hyperparameter posterior is empty: no (mu, tau) gave a finite density")
    logpost -= np.nanmax(logpost[np.isfinite(logpost)])
    post = np.exp(np.where(np.isfinite(logpost), logpost, -np.inf))
    total = post.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError("hyperparameter posterior did not normalise")
    post /= total

    flat = post.ravel()
    idx = rng.choice(flat.size, size=n_draws, p=flat)
    mu_d = mus[idx // len(taus)]
    tau_d = taus[idx % len(taus)]

    # slopes drawn from their conditional posterior given (mu, tau)
    draws = np.empty((n_draws, C))
    Sinv = linalg.pinvh(S)
    for n in range(n_draws):
        prec = Sinv + np.eye(C) / (tau_d[n] ** 2)
        cov = linalg.pinvh(prec)
        mean = cov @ (Sinv @ beta + one * mu_d[n] / (tau_d[n] ** 2))
        draws[n] = rng.multivariate_normal(mean, 0.5 * (cov + cov.T), method="eigh")

    def ci(x):
        return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]

    out = {
        "n_configs": C,
        "S_negative_eigenvalues_clipped": n_neg,
        "mu_posterior_mean": float(mu_d.mean()), "mu_ci": ci(mu_d),
        "tau_posterior_mean": float(tau_d.mean()), "tau_ci": ci(tau_d),
        "finite_set_mean_slope": float(draws.mean(axis=1).mean()),
        "finite_set_mean_slope_ci": ci(draws.mean(axis=1)),
        "finite_set_sd_slope": float(draws.std(axis=1).mean()),
        "finite_set_sd_slope_ci": ci(draws.std(axis=1)),
    }
    for delta in deltas:
        qp = (draws > delta).mean(axis=1)
        qm = (draws < -delta).mean(axis=1)
        minority = np.minimum(qp, qm)
        tag = f"delta_{delta:g}".replace(".", "p")
        out[f"share_positive_{tag}"] = float(qp.mean())
        out[f"share_positive_{tag}_ci"] = ci(qp)
        out[f"share_negative_{tag}"] = float(qm.mean())
        out[f"share_negative_{tag}_ci"] = ci(qm)
        out[f"minority_share_{tag}"] = float(minority.mean())
        out[f"minority_share_{tag}_ci"] = ci(minority)

    per_config = pd.DataFrame({
        "posterior_mean": draws.mean(axis=0),
        "ci_low": np.percentile(draws, 2.5, axis=0),
        "ci_high": np.percentile(draws, 97.5, axis=0),
        "p_positive": (draws > 0).mean(axis=0),
    })
    return out, per_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default=str(ROOT / "data" / "trajectory_table.csv"))
    ap.add_argument("--features", default=",".join(CONTINUOUS))
    ap.add_argument("--core-tasks-only", action="store_true")
    ap.add_argument("--maxiter", type=int, default=3000)
    ap.add_argument("--gtol", type=float, default=1e-5)
    ap.add_argument("--draws", type=int, default=4000)
    ap.add_argument("--mu-prior-sd", type=float, default=1.5)
    ap.add_argument("--tau-prior-sd", type=float, default=1.0)
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "hierarchical" / "conditional_two_stage"))
    a = ap.parse_args()

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(a.table)
    df["config"] = df["subset"].astype(str) + "/" + df["model"].astype(str)
    df["resolved"] = df["resolved"].astype(str).str.lower().isin(["true", "1"])
    if a.core_tasks_only:
        cov = df.groupby("instance_id")["config"].nunique()
        core = set(cov[cov >= 0.90 * df["config"].nunique()].index)
        df = df[df["instance_id"].isin(core)]
    print(f"[e4-2stage] {len(df)} rows, {df['config'].nunique()} configs, "
          f"{df['instance_id'].nunique()} tasks", flush=True)

    summaries = []
    for feat in [f.strip() for f in a.features.split(",")]:
        if feat not in df.columns:
            print(f"[e4-2stage] skip {feat}: not in table", flush=True)
            continue
        try:
            s1 = stage1(df, feat, a.maxiter, a.gtol)
        except Exception as exc:  # record the failure and continue
            print(f"[e4-2stage] STAGE1 FAILED {feat}: {type(exc).__name__}: {exc}", flush=True)
            summaries.append({"feature": feat, "error": f"stage1 {type(exc).__name__}: {exc}"})
            continue
        if s1 is None:
            continue
        beta, S, diag, info = s1
        diag.to_csv(out_dir / f"{feat}_stage1_configs.csv", index=False)
        np.save(out_dir / f"{feat}_beta.npy", beta)
        np.save(out_dir / f"{feat}_S.npy", S)
        print(f"[e4-2stage] {feat}: stage1 {info['rows']} rows / {info['strata']} strata / "
              f"{info['configs']} configs, {info['configs_flagged']} flagged, "
              f"{info['fit_seconds']}s", flush=True)

        keep = (diag["flag"] == "").to_numpy()
        if keep.sum() < 10:
            summaries.append({**info, "error": "too few identified configurations for stage 2"})
            continue
        try:
            s2, per_cfg = stage2(beta[keep], S[np.ix_(keep, keep)], mu_prior_sd=a.mu_prior_sd,
                                 tau_prior_sd=a.tau_prior_sd, n_draws=a.draws)
        except Exception as exc:
            print(f"[e4-2stage] STAGE2 FAILED {feat}: {type(exc).__name__}: {exc}", flush=True)
            summaries.append({**info, "error": f"stage2 {type(exc).__name__}: {exc}"})
            continue
        per_cfg.insert(0, "config", diag.loc[keep, "config"].to_numpy())
        per_cfg.to_csv(out_dir / f"{feat}_stage2_configs.csv", index=False)
        row = {**info, **{k: (json.dumps(v) if isinstance(v, list) else v) for k, v in s2.items()}}
        summaries.append(row)
        print(f"[e4-2stage] {feat}: tau={s2['tau_posterior_mean']:.3f} {s2['tau_ci']} | "
              f"mean slope={s2['finite_set_mean_slope']:.3f} | "
              f"minority(delta=0)={s2['minority_share_delta_0']:.3f} {s2['minority_share_delta_0_ci']} | "
              f"minority(delta=0.1)={s2['minority_share_delta_0p1']:.3f}", flush=True)
        pd.DataFrame(summaries).to_csv(out_dir / "conditional_two_stage_summary.csv", index=False)

    pd.DataFrame(summaries).to_csv(out_dir / "conditional_two_stage_summary.csv", index=False)
    print("[e4-2stage] wrote", out_dir / "conditional_two_stage_summary.csv")


if __name__ == "__main__":
    main()

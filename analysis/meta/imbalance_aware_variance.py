#!/usr/bin/env python3
"""Continuous per-configuration meta-analysis with an imbalance-aware variance.

The analytic rank-biserial variance (1-r^2)^2/(n1+n2-1) ignores group imbalance. A common
scalar cannot correct a bias that differs by configuration, because it rescales every
variance alike and leaves all relative inverse-variance weights unchanged. This module
therefore replaces the variance instead of scaling it.

Estimator. The rank-biserial r is an affine map of the AUC: A = (1 - r)/2 under the
paper's sign convention, so Var(r) = 4 Var(A). The Hanley-McNeil closed form for Var(A)
carries n1 and n2 separately:

    Q1 = A/(2-A),  Q2 = 2A^2/(1+A)
    Var(A) = [A(1-A) + (n1-1)(Q1 - A^2) + (n2-1)(Q2 - A^2)] / (n1 n2)

Group sizes. The effects files carry (effect, variance) but not n1/n2. n1+n2 is recovered
from the analytic formula, N = (1-r^2)^2/Var + 1, and split by the configuration's own
resolution rate from model_features.csv.

`hm_var` is imported by task_dependence.py (rq3_continuous.py carries its own copy). Run as a
script, the module writes I^2, tau^2, posterior direction splits and Higgins bands under
both variances.
"""
from __future__ import annotations
import csv, json, math, os, sys
from pathlib import Path

ROOT = Path(os.environ.get("EF_ROOT") or Path(__file__).resolve().parents[2])
EFF = ROOT / "data/effects"
FEATURES = ROOT / "data/configurations/model_features.csv"
OUT = ROOT / "results/rq3/imbalance_aware_variance.csv"
POST = 0.95

def norm_cdf(z): return 0.5*(1.0+math.erf(z/math.sqrt(2.0)))

def dl(y, v):
    w=[1.0/x if x>0 else 0.0 for x in v]; sw=sum(w)
    if sw<=0: return 0.0,0.0,0.0
    mu_f=sum(a*b for a,b in zip(w,y))/sw
    Q=sum(wi*(yi-mu_f)**2 for wi,yi in zip(w,y)); k=len(y)
    sw2=sum(x*x for x in w); den=sw-sw2/sw
    tau2=max(0.0,(Q-(k-1))/den) if den>0 else 0.0
    w2=[1.0/(x+tau2) if (x+tau2)>0 else 0.0 for x in v]
    mu=sum(a*b for a,b in zip(w2,y))/sum(w2) if sum(w2)>0 else mu_f
    i2=max(0.0,(Q-(k-1))/Q)*100 if Q>0 else 0.0
    return mu, tau2, i2

def direction_split(y, v):
    mu, tau2, _ = dl(y, v)
    pos=neg=0
    for yi, vi in zip(y, v):
        if tau2>0:
            prec=1.0/vi+1.0/tau2; pm=(yi/vi+mu/tau2)/prec; pv=1.0/prec
        else:
            pm, pv = mu, 1.0/sum(1.0/x for x in v)   # Var(mu-hat) under exact pooling
        sd=math.sqrt(pv) if pv>0 else 1e-12
        p=1.0-norm_cdf((0.0-pm)/sd)
        if p>POST: pos+=1
        elif p<1-POST: neg+=1
    return pos, neg, len(y)-pos-neg

def hm_var(r, n1, n2):
    A=(1.0-r)/2.0
    A=min(max(A,1e-6),1-1e-6)
    Q1=A/(2.0-A); Q2=2.0*A*A/(1.0+A)
    va=(A*(1-A)+(n1-1)*(Q1-A*A)+(n2-1)*(Q2-A*A))/(n1*n2)
    return max(4.0*va, 1e-12)

def band(i2): return "universal" if i2<25 else ("moderate" if i2<75 else "config-specific")

def main():
    res={}
    for row in csv.DictReader(open(FEATURES)):
        res[row["model_name"]]=(int(float(row["total_trajectories"])), float(row["resolution_rate"]))
    out=[]
    for f in sorted(EFF.glob("rq3_*.csv")):
        rows=list(csv.DictReader(open(f)))
        y=[float(r["effect"]) for r in rows]; v=[float(r["variance"]) for r in rows]
        v_hm=[]; bad=0
        for r_, yi, vi in zip(rows, y, v):
            N=(1.0-yi*yi)**2/vi+1.0                      # exact inversion of the analytic formula
            key=r_["model_key"].split("/",1)[-1]
            if key not in res: bad+=1; v_hm.append(vi); continue
            rate=res[key][1]
            n1=max(5, int(round(rate*N))); n2=max(5, int(round(N))-n1)
            v_hm.append(hm_var(yi, n1, n2))
        mu_a, tau_a, i2_a = dl(y, v); mu_h, tau_h, i2_h = dl(y, v_hm)
        pa=direction_split(y, v); ph=direction_split(y, v_hm)
        agr=lambda s: (max(s[0],s[1])/(s[0]+s[1])*100 if s[0]+s[1] else float('nan'))
        out.append(dict(feature=f.stem, K=len(rows), unmatched=bad,
                        i2_analytic=round(i2_a,2), i2_imbalance=round(i2_h,2),
                        band_analytic=band(i2_a), band_imbalance=band(i2_h),
                        tau2_analytic=round(tau_a,6), tau2_imbalance=round(tau_h,6),
                        split_analytic=f"{pa[0]}/{pa[1]}/{pa[2]}", split_imbalance=f"{ph[0]}/{ph[1]}/{ph[2]}",
                        agree_analytic=round(agr(pa),1), agree_imbalance=round(agr(ph),1),
                        class_analytic=("stable" if agr(pa)>=90 else "unstable"),
                        class_imbalance=("stable" if agr(ph)>=90 else "unstable"),
                        mean_var_ratio=round(sum(v)/sum(v_hm),3)))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    w=csv.DictWriter(open(OUT,"w"), fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    hdr=f"{'feature':30s}{'I2 an':>8s}{'I2 HM':>8s}{'band change':>26s}{'split an':>12s}{'split HM':>12s}{'class change':>22s}"
    print(hdr); print("-"*len(hdr))
    for r in out:
        bc = "" if r['band_analytic']==r['band_imbalance'] else f"  {r['band_analytic']}->{r['band_imbalance']}"
        cc = "" if r['class_analytic']==r['class_imbalance'] else f"  {r['class_analytic']}->{r['class_imbalance']}"
        print(f"{r['feature'].replace('rq3_',''):30s}{r['i2_analytic']:>8.1f}{r['i2_imbalance']:>8.1f}{bc:>26s}{r['split_analytic']:>12s}{r['split_imbalance']:>12s}{cc:>22s}")
    print(f"\nwrote {OUT.relative_to(ROOT)}")
    print("unmatched configurations:", sum(r['unmatched'] for r in out))

if __name__ == "__main__":
    main()

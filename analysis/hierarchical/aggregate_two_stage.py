#!/usr/bin/env python3
"""Aggregate the per-feature outputs of conditional_two_stage.py into one CSV.

When the model is run as one process per feature, every process writes the same
`conditional_two_stage_summary.csv`. The aggregate is therefore rebuilt from the per-feature
artifacts plus each run's log line. Arguments: <output dir> <log dir>.
"""
import csv, re, sys
from pathlib import Path

OUT = Path(sys.argv[1]); LOGS = Path(sys.argv[2])
rx = re.compile(r"\[e4-2stage\] (\S+): tau=([\d.]+) \[([\d.]+), ([\d.]+)\] \| mean slope=(-?[\d.]+) \| "
                r"minority\(delta=0\)=([\d.]+) \[([\d.]+), ([\d.]+)\] \| minority\(delta=0\.1\)=([\d.]+)")
rows = []
for log in sorted(LOGS.glob("*.log")):
    txt = log.read_text()
    m = rx.search(txt)
    if not m:
        print(f"  no stage-2 line in {log.name}", file=sys.stderr); continue
    feat = m.group(1)
    s1 = OUT / f"{feat}_stage1_configs.csv"
    total = flagged = 0
    if s1.exists():
        for r in csv.DictReader(open(s1)):
            total += 1
            if (r.get("flag") or "").strip():
                flagged += 1
    st = re.search(r"stage1 (\d+) rows / (\d+) strata / (\d+) configs, (\d+) flagged, ([\d.]+)s", txt)
    rows.append({
        "feature": feat,
        "rows_fitted": st.group(1) if st else "",
        "strata": st.group(2) if st else "",
        "configs_stage1": total or (st.group(3) if st else ""),
        "configs_flagged": flagged or (st.group(4) if st else ""),
        "n_configs": (total - flagged) if total else "",
        "tau_posterior_mean": m.group(2),
        "tau_ci_low": m.group(3), "tau_ci_high": m.group(4),
        "finite_set_mean_slope": m.group(5),
        "minority_share_delta_0": m.group(6),
        "minority_ci_low": m.group(7), "minority_ci_high": m.group(8),
        "minority_share_delta_0p1": m.group(9),
        "stage1_seconds": st.group(5) if st else "",
    })
dest = OUT / "conditional_two_stage_all.csv"
with open(dest, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print(f"{len(rows)} features -> {dest}")
for r in rows:
    print(f"  {r['feature'][:27]:27s} K={r['n_configs']:>4} tau={float(r['tau_posterior_mean']):.3f} "
          f"minority(0)={float(r['minority_share_delta_0']):.3f}")

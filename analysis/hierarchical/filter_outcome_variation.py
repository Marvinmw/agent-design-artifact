#!/usr/bin/env python3
"""Drop configurations with no outcome variation before the conditional model sees them.

A configuration whose recorded outcome never varies would enter stage 1 of
`conditional_two_stage.py` as a block of pure failures (or successes): it gets its own separated
slope and is flagged, but while it is in stage 1 it still occupies task strata and still
contributes to the pooled standard deviation that every slope is expressed in. It is
therefore removed beforehand.

Rule, stated on the table alone: a configuration is dropped when its resolved count or its
unresolved count is zero. The removed configurations are printed and written to a JSON
audit beside the filtered table.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

TRUTHY = ("true", "1")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--audit", default=None)
    a = ap.parse_args()

    df = pd.read_csv(a.table, low_memory=False)
    df["__cfg"] = df["subset"].astype(str) + "/" + df["model"].astype(str)
    resolved = df["resolved"].astype(str).str.lower().isin(TRUTHY)

    g = resolved.groupby(df["__cfg"]).agg(["sum", "size"])
    g.columns = ["resolved", "rows"]
    g["unresolved"] = g["rows"] - g["resolved"]
    drop = g[(g["resolved"] == 0) | (g["unresolved"] == 0)]

    kept = df[~df["__cfg"].isin(drop.index)].drop(columns="__cfg")
    out = Path(a.out)
    kept.to_csv(out, index=False)

    audit = {
        "source_table": str(a.table),
        "filtered_table": str(out),
        "rule": "drop a configuration whose resolved count or unresolved count is zero",
        "rows_in": int(len(df)),
        "rows_out": int(len(kept)),
        "configs_in": int(g.shape[0]),
        "configs_out": int(g.shape[0] - drop.shape[0]),
        "dropped": [
            {"config": c, "rows": int(r["rows"]), "resolved": int(r["resolved"]),
             "unresolved": int(r["unresolved"])}
            for c, r in drop.iterrows()
        ],
    }
    dest = Path(a.audit) if a.audit else out.with_suffix(".audit.json")
    dest.write_text(json.dumps(audit, indent=1))

    print(f"[filter] {len(df)} rows / {g.shape[0]} configs -> "
          f"{len(kept)} rows / {g.shape[0] - drop.shape[0]} configs")
    for c, r in drop.iterrows():
        print(f"[filter] dropped {c}  rows={int(r['rows'])} "
              f"resolved={int(r['resolved'])} unresolved={int(r['unresolved'])}")
    print(f"[filter] wrote {out}\n[filter] audit {dest}")


if __name__ == "__main__":
    main()

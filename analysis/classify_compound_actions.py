#!/usr/bin/env python3
"""Classify shell redirects, reproduction script runs and test generation stages.

A file write is a modification, while running a reproduction script is a test.
The input trajectories are copied to the output directory with the applicable
action categories updated.
"""
import argparse
import json
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

CD_PREFIX = re.compile(r'^(?:cd\s+\S+|pushd\s+\S+|popd)\s*(?:&&|;)\s*(.+)', re.I | re.S)
WRITE_REDIRECT = re.compile(r'^(?:cat|tee|printf)\b[^|<>\n]*>\s*\S+', re.I)
REPRO = re.compile(r'^(?:(?:bash|sh|zsh)\s+\S*repro\w*\.sh|python3?\s+\S*repro\w*\.py|\./\S*repro\w*\.(?:sh|py))\b', re.I)
TESTGEN = re.compile(r'^(?:generate|create|write)_\w*test\w*\b', re.I)


def new_label(action: str, current: str):
    """The label this turn should carry, or None to leave it alone."""
    a = (action or "").strip()
    if not a:
        return None
    for _ in range(3):                      # chained cd prefixes, as the classifier recurses
        m = CD_PREFIX.match(a)
        if not m:
            break
        a = m.group(1).strip()
    if WRITE_REDIRECT.match(a):
        return "modification" if current != "modification" else None
    if TESTGEN.match(a):
        return "modification" if current != "modification" else None
    if REPRO.match(a):
        return "test" if current != "test" else None
    return None


def process(args):
    src_model, dst_model = Path(args[0]), Path(args[1])
    dst_model.mkdir(parents=True, exist_ok=True)
    changes = Counter()
    turns = files = 0
    for f in sorted(src_model.glob("*.json")):
        try:
            d = json.load(open(f, encoding="utf-8", errors="replace"))
        except Exception:
            continue
        files += 1
        touched = False
        for t in d.get("turns") or []:
            turns += 1
            cur = t.get("action_type") or "unknown"
            nl = new_label(t.get("action"), cur)
            if nl:
                changes[f"{cur}->{nl}"] += 1
                t["action_type"] = nl
                touched = True
        json.dump(d, open(dst_model / f.name, "w", encoding="utf-8"))
        if touched:
            changes["files_touched"] += 1
    return src_model.name, files, turns, changes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--diff", required=True)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()

    src, dst = Path(a.src), Path(a.dst)
    jobs = []
    for sub in ("bash-only", "verified"):
        for md in sorted((src / sub).iterdir()):
            if md.is_dir():
                jobs.append((str(md), str(dst / sub / md.name)))
    print(f"{len(jobs)} model directories -> {dst}", flush=True)

    total = Counter()
    per_model = {}
    n_files = n_turns = 0
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for i, (name, files, turns, changes) in enumerate(ex.map(process, jobs), 1):
            total.update(changes)
            n_files += files
            n_turns += turns
            changed = sum(v for k, v in changes.items() if "->" in k)
            per_model[name] = {"turns": turns, "changed": changed,
                               "share": round(changed / turns, 5) if turns else 0}
            if i % 20 == 0:
                print(f"  {i}/{len(jobs)} dirs, {n_turns:,} turns", flush=True)

    matrix = {k: v for k, v in sorted(total.items(), key=lambda kv: -kv[1]) if "->" in k}
    changed_total = sum(matrix.values())
    report = {"src": str(src), "dst": str(dst), "n_models": len(per_model), "n_files": n_files,
              "n_turns": n_turns, "n_changed": changed_total,
              "change_rate": round(changed_total / max(1, n_turns), 5),
              "change_matrix": matrix,
              "top_models": dict(sorted(((k, v) for k, v in per_model.items()),
                                        key=lambda kv: -kv[1]["share"])[:15]),
              "per_model": per_model}
    Path(a.diff).parent.mkdir(parents=True, exist_ok=True)
    json.dump(report, open(a.diff, "w"), indent=1)

    print(f"\n{n_turns:,} turns in {len(per_model)} configurations; {changed_total:,} relabelled "
          f"({changed_total / max(1, n_turns) * 100:.2f}%)")
    for k, v in matrix.items():
        print(f"  {k:32s} {v:8,d}")
    print("\nconfigurations moved most:")
    for m, v in list(report["top_models"].items())[:8]:
        print(f"  {v['share']*100:5.2f}%  {m[:60]:60s} {v['changed']:6,d}/{v['turns']:,}")
    print("\nwritten to", a.diff)


if __name__ == "__main__":
    main()

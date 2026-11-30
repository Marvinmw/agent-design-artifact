#!/usr/bin/env python3
"""Classify the substantive command after a shell directory change.

Apply the shared shell classifier to turns labeled as navigation. Other labels
are preserved because some parsers assign categories from structured tool events.
"""
import argparse
import json
import sys
from pathlib import Path

from analysis.parsers.base import ActionClassifier


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", required=True, type=Path)
    parser.add_argument("--dst", required=True, type=Path)
    parser.add_argument("--diff", required=True, type=Path)
    args = parser.parse_args()
    if args.src.resolve() == args.dst.resolve():
        parser.error("--src and --dst must be different directories")
    n_files = 0
    n_turns = 0
    n_changed = 0
    change_matrix = {}  # (old, new) -> count

    subsets = ["bash-only", "verified"]
    for subset in subsets:
        src_subset = args.src / subset
        if not src_subset.exists():
            continue
        for model_dir in src_subset.iterdir():
            if not model_dir.is_dir():
                continue
            dst_model_dir = args.dst / subset / model_dir.name
            dst_model_dir.mkdir(parents=True, exist_ok=True)
            for traj_file in model_dir.glob("*.json"):
                try:
                    d = json.loads(traj_file.read_text())
                except Exception as e:
                    print(f"[skip] {traj_file}: {e}", file=sys.stderr)
                    continue
                n_files += 1
                if isinstance(d, dict) and "turns" in d:
                    for turn in d["turns"]:
                        action = (turn.get("action") or "").strip()
                        n_turns += 1
                        old_type = turn.get("action_type")
                        if not action or old_type != "navigation":
                            continue
                        new_type = ActionClassifier.classify(action).value
                        if new_type != old_type:
                            n_changed += 1
                            key = f"{old_type}->{new_type}"
                            change_matrix[key] = change_matrix.get(key, 0) + 1
                            turn["action_type_original"] = old_type
                            turn["action_type"] = new_type
                (dst_model_dir / traj_file.name).write_text(json.dumps(d, indent=None))
                if n_files % 5000 == 0:
                    print(f"[progress] {n_files} files, {n_turns} turns scanned, {n_changed} changed so far")

    summary = {
        "n_files": n_files,
        "n_turns": n_turns,
        "n_changed": n_changed,
        "change_rate": n_changed / n_turns if n_turns else 0,
        "change_matrix": dict(sorted(change_matrix.items(), key=lambda kv: -kv[1])),
    }
    args.diff.parent.mkdir(parents=True, exist_ok=True)
    args.diff.write_text(json.dumps(summary, indent=2))

    print(f"\n[done] {n_files} files, {n_turns} turns")
    print(f"[done] {n_changed} action_type changes ({summary['change_rate']:.2%} of all turns)")
    print("\nChange matrix (old_type -> new_type : count):")
    for k, v in sorted(change_matrix.items(), key=lambda kv: -kv[1]):
        print(f"  {k}: {v}")
    print(f"\n[saved] {args.diff}")
    print(f"[saved corpus] {args.dst}")


if __name__ == "__main__":
    main()

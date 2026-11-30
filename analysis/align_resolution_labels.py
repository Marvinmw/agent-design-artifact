#!/usr/bin/env python3
"""Join resolution labels from official submission outcome records.

Normalize instance ID decorations for the reports listed in TARGETS. For
submissions with flat reports, read the resolved flag directly. The parsed
trajectory files are updated in place.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

DECORATION = re.compile(r"_traj$|^instance_")


def canonical(instance_id: str) -> str:
    return DECORATION.sub("", instance_id)


# Keys identify the submissions and their expected counts of resolved tasks.
TARGETS = {
    "verified/20241016_composio_swekit": {"source": "results_json", "expect": 203},
    "verified/20241025_composio_swekit": {"source": "results_json", "expect": 243},
    "verified/20250110_blackboxai_agent_v1.1": {"source": "results_json", "expect": 314},
    "bash-only/20250726_mini-v1.0.0_gemini-2.5-flash": {"source": "flat_report", "expect": 123},
}


def resolved_ids_from_results_json(raw_cfg: Path) -> set[str]:
    data = json.load(open(raw_cfg / "results" / "results.json"))
    listed = data.get("resolved")
    if not isinstance(listed, list):
        raise SystemExit(f"{raw_cfg}: results.json has no 'resolved' list")
    return set(listed)


def resolved_ids_from_flat_reports(raw_cfg: Path) -> set[str]:
    """One flat report.json per instance directory: {'resolved': bool, ...}."""
    out = set()
    seen = 0
    for rp in (raw_cfg / "logs").glob("*/report.json"):
        try:
            d = json.load(open(rp))
        except Exception:
            continue
        if "resolved" not in d:
            raise SystemExit(f"{rp}: not the flat schema this source expects")
        seen += 1
        if d["resolved"] is True:
            out.add(rp.parent.name)
    if not seen:
        raise SystemExit(f"{raw_cfg}: no flat reports found")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True, help="parsed corpus to repair in place")
    ap.add_argument("--raw-dir", required=True, help="root of the raw submissions")
    ap.add_argument("--diff", required=True, help="output path for the reconciliation report")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    corpus = Path(a.corpus)
    raw = Path(a.raw_dir)
    report = {"corpus": str(corpus), "configs": {}}
    total_changed = 0
    pending_updates: list[tuple[Path, bool]] = []

    for key, spec in TARGETS.items():
        subset, model = key.split("/", 1)
        cfg_dir = corpus / subset / model
        if not cfg_dir.is_dir():
            raise SystemExit(f"missing corpus directory: {cfg_dir}")
        files = [p for p in sorted(cfg_dir.glob("*.json")) if p.name != "_summary.json"]

        if spec["source"] == "results_json":
            target_ids = resolved_ids_from_results_json(raw / subset / model)
        else:
            target_ids = resolved_ids_from_flat_reports(raw / subset / model)

        changed, already, matched = [], 0, 0
        for p in files:
            d = json.load(open(p, encoding="utf-8"))
            iid = str(d.get("instance_id") or p.stem)
            want = canonical(iid) in target_ids
            if want:
                matched += 1
            cur = bool(d.get("resolved", False))
            if cur == want:
                already += 1
                continue
            changed.append({"file": p.name, "instance_id": iid,
                            "canonical": canonical(iid), "from": cur, "to": want})
            pending_updates.append((p, want))

        if matched != spec["expect"]:
            raise SystemExit(
                f"{key}: matched {matched} trajectories against {len(target_ids)} resolved IDs, "
                f"expected {spec['expect']}.")

        report["configs"][key] = {
            "source": spec["source"],
            "trajectories": len(files),
            "source_resolved_ids": len(target_ids),
            "matched": matched,
            "changed": len(changed),
            "unchanged": already,
            "examples": changed[:5],
        }
        total_changed += len(changed)
        print(f"  {key:52s} {len(files):5d} files  matched={matched:4d}  changed={len(changed):4d}"
              + ("   [dry run]" if a.dry_run else ""))

    report["total_changed"] = total_changed
    if not a.dry_run:
        report_path = Path(a.diff)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        for path, resolved in pending_updates:
            trajectory = json.loads(path.read_text(encoding="utf-8"))
            trajectory["resolved"] = resolved
            path.write_text(json.dumps(trajectory), encoding="utf-8")
        report_path.write_text(json.dumps(report, indent=1), encoding="utf-8")
        print(f"\n{total_changed} labels updated; "
              f"diff written to {a.diff}")
    else:
        print(f"\n[dry run] would change {total_changed} labels; nothing written")
    return 0


if __name__ == "__main__":
    sys.exit(main())

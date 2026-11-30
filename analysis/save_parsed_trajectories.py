#!/usr/bin/env python3
"""Parse raw trajectories and save normalized JSON."""

from __future__ import annotations

import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from analysis.parsers.base import Trajectory
from analysis.parsers.unified_parser import UnifiedParser


def trajectory_to_dict(traj: Trajectory) -> dict:
    return {
        "instance_id": traj.instance_id,
        "model_name": traj.model_name,
        "subset": traj.subset,
        "prompt": traj.prompt,
        "system_prompt": traj.system_prompt,
        "resolved": traj.resolved,
        "patch": traj.patch,
        "exit_status": traj.exit_status,
        "format_type": traj.format_type,
        "cost": traj.cost,
        "api_calls": traj.api_calls,
        "turns": [turn.to_dict() for turn in traj.turns],
    }


def build_summary(model_name: str, subset: str, trajectories: list[Trajectory]) -> dict:
    total_turns = sum(len(traj.turns) for traj in trajectories)
    zero_turn_trajectories = sum(1 for traj in trajectories if not traj.turns)
    resolved_count = sum(1 for traj in trajectories if traj.resolved)
    action_counter = Counter()
    format_counter = Counter(traj.format_type for traj in trajectories)

    for traj in trajectories:
        for turn in traj.turns:
            action_counter[turn.action_type.value] += 1

    return {
        "model_name": model_name,
        "subset": subset,
        "total_trajectories": len(trajectories),
        "total_turns": total_turns,
        "zero_turn_trajectories": zero_turn_trajectories,
        "resolved_count": resolved_count,
        "resolution_rate": (resolved_count / len(trajectories)) if trajectories else 0.0,
        "unknown_action_rate": (action_counter.get("unknown", 0) / total_turns) if total_turns else 0.0,
        "dominant_format_type": format_counter.most_common(1)[0][0] if format_counter else "unknown",
        "format_type_counts": dict(format_counter),
        "timestamp": datetime.now().isoformat(),
    }


def save_model_trajectories(parser: UnifiedParser, subset: str, model_name: str, output_dir: Path) -> int:
    trajectories = parser.parse_model(subset, model_name)
    if not trajectories:
        print(f"  No trajectories found for {model_name}")
        return 0

    model_output_dir = output_dir / subset / model_name
    model_output_dir.mkdir(parents=True, exist_ok=True)

    for traj in trajectories:
        traj_file = model_output_dir / f"{traj.instance_id}.json"
        with open(traj_file, "w", encoding="utf-8") as handle:
            json.dump(trajectory_to_dict(traj), handle, indent=2, ensure_ascii=False)

    summary = build_summary(model_name, subset, trajectories)
    with open(model_output_dir / "_summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)

    print(f"  Saved {len(trajectories)} trajectories to {model_output_dir}")
    return len(trajectories)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Parse raw trajectories into normalized JSON")
    parser.add_argument("--base-path", default="experiments/evaluation", help="Path to raw evaluation data")
    parser.add_argument("--output-dir", default="parsed_trajectories", help="Output directory for parsed data")
    parser.add_argument("--subset", default=None, help="Specific subset to parse")
    parser.add_argument("--model", default=None, help="Specific model to parse")
    args = parser.parse_args()

    base_path = Path(args.base_path)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    unified_parser = UnifiedParser(str(base_path))
    subsets = [args.subset] if args.subset else ["bash-only", "verified"]
    total_saved = 0

    for subset in subsets:
        subset_path = base_path / subset
        if not subset_path.exists():
            print(f"Subset not found: {subset_path}")
            continue

        model_names = [args.model] if args.model else sorted(d.name for d in subset_path.iterdir() if d.is_dir())
        print(f"\n{'=' * 60}")
        print(f"Processing subset: {subset}")
        print(f"{'=' * 60}")
        print(f"Found {len(model_names)} models")

        for model_name in model_names:
            print(f"\nProcessing: {model_name}")
            total_saved += save_model_trajectories(unified_parser, subset, model_name, output_dir)

    print(f"\n{'=' * 60}")
    print(f"COMPLETE: Saved {total_saved} total trajectories")
    print(f"Output directory: {output_dir}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()

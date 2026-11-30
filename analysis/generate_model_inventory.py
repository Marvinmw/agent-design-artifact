#!/usr/bin/env python3
"""Generate a model inventory for bash-only and verified subsets."""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis.rq.common import infer_framework, infer_llm_family, infer_llm_series, iter_parsed_model_dirs


LLM_TAG_PATTERNS = [
    r"claude[-_ ]?sonnet[-_ ]?4[-_ ]?5",
    r"claude[-_ ]?4[-_ ]?sonnet[-_ ]?\d{8}",
    r"claude[-_ ]?sonnet[-_ ]?4[-_ ]?\d{8}",
    r"claude[-_ ]?4[-_ ]?sonnet",
    r"claude[-_ ]?3(?:[.-]?5)?[-_ ]?sonnet(?:[-_ ]?\d{8}|[-_ ]?updated)?",
    r"claude[-_ ]?3[-_ ]?7[-_ ]?sonnet(?:[-_ ]?\d{8})?",
    r"claude3(?:[.-]?5)?sonnet",
    r"claude3opus",
    r"claude[-_ ]?4[-_ ]?opus",
    r"claude[-_ ]?3[-_ ]?5[-_ ]?haiku",
    r"gpt4o(?:[-_ ]?mini)?(?:[-_ ]?\d{4}(?:[-_]\d{2}[-_]\d{2})?)?",
    r"gpt[-_ ]?4o(?:[-_ ]?mini)?(?:[-_ ]?\d{4}(?:[-_]\d{2}[-_]\d{2})?)?",
    r"gpt[-_ ]?4(?:\.\d)?(?:[-_ ]?mini)?(?:[-_ ]?\d{4}(?:[-_]\d{2}[-_]\d{2})?)?",
    r"o[34](?:[-_ ]?mini)?",
    r"gpt[-_ ]?oss(?:[-_ ]?\d+)?",
    r"gemini[-_ ]?\d(?:\.\d)?(?:[-_ ]?(?:pro|flash))?(?:[-_ ]?preview)?",
    r"qwen(?:2\.5)?[-_ ]?\d+[ab]?",
    r"llama[-_ ]?\d(?:[-_ ][a-z]+)?[-_ ]?\d+[ab]?(?:[-_ ]?instruct)?",
    r"deepseek[-_ ]?[a-z0-9.]+",
    r"kimi[-_ ]?[a-z0-9.]+",
    r"glm[-_ ]?[a-z0-9.]+",
    r"minimax[-_ ]?[a-z0-9.]+",
    r"devstral[-_ ]?[a-z0-9.]+",
]

NORMALIZED_MODEL_PATTERNS = [
    (r"claude[-_ ]?opus[-_ ]?4[-_ ]?5|opus[-_ ]?4[-_ ]?5", "claude-4.5-opus"),
    (r"claude[-_ ]?(?:sonnet[-_ ]?)?4[-_ ]?5(?:[-_ ]?sonnet)?|sonnet[-_ ]?4[-_ ]?5", "claude-4.5-sonnet"),
    (r"claude[-_ ]?4[-_ ]?opus|claude[-_ ]?opus[-_ ]?4|opus[-_ ]?4", "claude-4-opus"),
    (r"claude[-_ ]?3[-_ ]?5[-_ ]?haiku|claude[-_ ]?3[.]?5[-_ ]?haiku|haiku[-_ ]?20241022", "claude-3.5-haiku"),
    (r"claude[-_ ]?3[-_ ]?7[-_ ]?sonnet|claude[-_ ]?3[.]?7[-_ ]?sonnet", "claude-3.7-sonnet"),
    (r"claude[-_ ]?4[-_ ]?sonnet|claude[-_ ]?sonnet[-_ ]?4(?![-_ ]?5)|claude_4_sonnet", "claude-4-sonnet"),
    (r"claude[-_ ]?3[-_ ]?5[-_ ]?sonnet|claude[-_ ]?3[.]?5[-_ ]?sonnet|claude3[.]?5sonnet|claude3[.]?5|sonnet[-_ ]?20241022", "claude-3.5-sonnet"),
    (r"claude3opus|claude[-_ ]?3[-_ ]?opus", "claude-3-opus"),
    (r"gpt4o(?:[-_ ]?mini)?|gpt[-_ ]?4o(?:[-_ ]?mini)?", None),
    (r"gpt[-_ ]?4(?:\.\d)(?:[-_ ]?mini)?", None),
    (r"gpt[-_ ]?5(?:\.\d)?(?:[-_ ]?(?:mini|nano|codex))?", None),
    (r"o[34](?:[-_ ]?mini)?", None),
    (r"gemini[-_ ]?\d(?:\.\d)?(?:[-_ ]?(?:pro|flash))?(?:[-_ ]?preview)?", None),
    (r"qwen[0-9._-]*[-_ ]?coder[-_ ]?\d+[ab]?(?:[-_ ]?a\d+[ab]?)?(?:[-_ ]?instruct)?", None),
    (r"qwen(?:2[._-]?5)?[-_ ]?\d+[ab]?(?:[-_ ]?(?:retriever|editor))?", None),
    (r"qwencoder\d+[ab]?(?:a\d+[ab]?)?", None),
    (r"llama[-_ ]?4[-_ ]?(?:maverick|scout)[-_ ]?\d+[ab]?(?:[-_ ]?instruct)?", None),
    (r"deepseek[-_ ]?[a-z0-9.]+", None),
    (r"kimi[-_ ]?[a-z0-9.]+", None),
    (r"glm[-_ ]?[a-z0-9.]+", None),
    (r"minimax[-_ ]?[a-z0-9.]+", None),
    (r"devstral[-_ ]?[a-z0-9.]+", None),
]


def load_summary(model_dir: Path) -> Dict[str, object]:
    summary_path = model_dir / "_summary.json"
    if not summary_path.exists():
        return {}
    with open(summary_path, encoding="utf-8") as handle:
        return json.load(handle)


def detect_format_type(model_dir: Path, summary: Dict[str, object]) -> str:
    summary_format = str(summary.get("dominant_format_type", "") or "").strip()
    if summary_format:
        return summary_format
    for path in sorted(model_dir.glob("*.json")):
        if path.name == "_summary.json":
            continue
        try:
            with open(path, encoding="utf-8") as handle:
                payload = json.load(handle)
        except (OSError, json.JSONDecodeError):
            continue
        format_type = str(payload.get("format_type", "") or "").strip()
        if format_type:
            return format_type
    return "unknown"


def load_validation_map(parsed_dir: Path) -> Dict[tuple[str, str], Dict[str, object]]:
    path = parsed_dir / "validation_report.json"
    if not path.exists():
        return {}
    rows = json.load(open(path, encoding="utf-8"))
    return {(str(row["subset"]), str(row["model"])): row for row in rows}


def load_quality_map(results_dir: Path) -> Dict[tuple[str, str], Dict[str, object]]:
    candidates = [
        results_dir / "metadata" / "data_quality.json",
        results_dir / "data_quality.json",
    ]
    for path in candidates:
        if not path.exists():
            continue
        payload = json.load(open(path, encoding="utf-8"))
        rows = payload.get("per_model", []) or []
        return {(str(row["subset"]), str(row["model_name"])): row for row in rows}
    return {}


def load_research_tier_map(results_dir: Path) -> Dict[tuple[str, str], Dict[str, object]]:
    candidates = [
        results_dir / "metadata" / "research_ready_data_list.csv",
        results_dir / "research_ready_data_list.csv",
    ]
    for path in candidates:
        if not path.exists():
            continue
        mapping: Dict[tuple[str, str], Dict[str, object]] = {}
        with open(path, encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                mapping[(str(row["subset"]), str(row["model_name"]))] = row
        return mapping
    return {}


def resolve_metadata_source_csv(output_dir: Path, metadata_source_csv: Optional[Path]) -> Optional[Path]:
    if metadata_source_csv:
        return metadata_source_csv if metadata_source_csv.exists() else None
    candidates = [
        output_dir / "metadata" / "model_inventory.csv",
        output_dir / "model_inventory.csv",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def load_metadata_override_map(path: Optional[Path]) -> Dict[tuple[str, str], Dict[str, str]]:
    if path is None or not path.exists():
        return {}
    override_map: Dict[tuple[str, str], Dict[str, str]] = {}
    with open(path, encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            # The provided configuration table uses model_name and framework.
            model_directory = row.get("model_directory") or row["model_name"]
            key = (str(row["subset"]), str(model_directory))
            override_map[key] = {
                "agent_framework": str(row.get("agent_framework") or row.get("framework") or ""),
                "llm_family": str(row.get("llm_family", "") or ""),
                "llm_series": str(row.get("llm_series", "") or ""),
                "model_name_normalized": str(row.get("model_name_normalized", "") or ""),
                "model_variant_tag": str(row.get("model_variant_tag", "") or ""),
                "format_type": str(row.get("format_type", "") or ""),
            }
    return override_map


def extract_llm_tag(model_name: str) -> str:
    lowered = model_name.lower()
    matches = []
    for pattern in LLM_TAG_PATTERNS:
        match = re.search(pattern, lowered)
        if match:
            matches.append(match.group(0))
    if matches:
        matches.sort(key=len, reverse=True)
        return matches[0]
    suffix = re.sub(r"^\d{8}_", "", lowered)
    return suffix


def canonicalize_model_token(token: str) -> str:
    normalized = re.sub(r"[_ ]+", "-", token.lower()).strip("-")
    normalized = re.sub(r"-\d{4}-\d{2}-\d{2}$", "", normalized)
    normalized = re.sub(r"-\d{8}$", "", normalized)
    normalized = re.sub(r"-(?:instruct|experimental|updated|high)$", "", normalized)
    normalized = normalized.replace("gpt4o-mini", "gpt-4o-mini")
    normalized = normalized.replace("gpt4o", "gpt-4o")
    normalized = normalized.replace("qwen2-5", "qwen2.5")
    normalized = normalized.replace("qwen2_5", "qwen2.5")
    normalized = normalized.replace("claude-sonnet-4", "claude-4-sonnet")
    normalized = normalized.replace("claude-sonnet-4-5", "claude-4.5-sonnet")
    normalized = normalized.replace("claude-opus-4-5", "claude-4.5-opus")
    normalized = normalized.replace("claude-opus-4", "claude-4-opus")
    return normalized


def extract_model_name_normalized(model_name: str) -> str:
    lowered = model_name.lower()
    names: List[str] = []
    used_spans: List[tuple[int, int]] = []
    for pattern, replacement in NORMALIZED_MODEL_PATTERNS:
        for match in re.finditer(pattern, lowered):
            span = match.span()
            if any(not (span[1] <= used_start or span[0] >= used_end) for used_start, used_end in used_spans):
                continue
            value = replacement or canonicalize_model_token(match.group(0))
            if value and value not in names:
                names.append(value)
                used_spans.append(span)
    if names:
        return "|".join(names)
    return canonicalize_model_token(extract_llm_tag(model_name))


def build_rows(parsed_dir: Path, results_dir: Path, metadata_source_csv: Optional[Path] = None) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    validation_map = load_validation_map(parsed_dir)
    quality_map = load_quality_map(results_dir)
    tier_map = load_research_tier_map(results_dir)
    override_map = load_metadata_override_map(resolve_metadata_source_csv(results_dir, metadata_source_csv))
    for subset, model_dir in iter_parsed_model_dirs(parsed_dir):
        summary = load_summary(model_dir)
        format_type = detect_format_type(model_dir, summary)
        framework = infer_framework(model_dir.name, format_type, subset)
        llm_family = infer_llm_family(model_dir.name)
        llm_series = infer_llm_series(model_dir.name)
        model_name_normalized = extract_model_name_normalized(model_dir.name)
        model_variant_tag = extract_llm_tag(model_dir.name)
        overrides = override_map.get((subset, model_dir.name), {})
        if overrides:
            framework = overrides.get("agent_framework") or framework
            llm_family = overrides.get("llm_family") or llm_family
            llm_series = overrides.get("llm_series") or llm_series
            model_name_normalized = overrides.get("model_name_normalized") or model_name_normalized
            model_variant_tag = overrides.get("model_variant_tag") or model_variant_tag
            format_type = overrides.get("format_type") or format_type
        validation = validation_map.get((subset, model_dir.name), {})
        quality = quality_map.get((subset, model_dir.name), {})
        tier = tier_map.get((subset, model_dir.name), {})
        rows.append(
            {
                "subset": subset,
                "model_directory": model_dir.name,
                "agent_framework": framework,
                "llm_family": llm_family,
                "llm_series": llm_series,
                "model_name_normalized": model_name_normalized,
                "model_variant_tag": model_variant_tag,
                "format_type": format_type,
                "total_trajectories": int(summary.get("total_trajectories", 0) or 0),
                "total_turns": int(summary.get("total_turns", 0) or 0),
                "resolution_rate": float(summary.get("resolution_rate", 0.0) or 0.0),
                "research_tier": str(tier.get("tier", "")),
                "validation_issue_count": len(validation.get("issues", []) or []),
                "validation_issues": "|".join(validation.get("issues", []) or []),
                "parsed_count": int(validation.get("parsed_count", 0) or 0),
                "raw_count": int(validation.get("raw_count", 0) or 0),
                "resolution_mismatches": int(validation.get("resolution_mismatches", 0) or 0),
                "validation_unknown_action_rate": float(validation.get("unknown_action_rate", 0.0) or 0.0),
                "validation_empty_thought_rate": float(validation.get("empty_thought_rate", 0.0) or 0.0),
                "quality_unknown_rate": float(quality.get("unknown_rate", 0.0) or 0.0),
                "quality_empty_thought_rate": float(quality.get("empty_thought_rate", 0.0) or 0.0),
                "quality_zero_turn_trajectories": int(quality.get("zero_turn_trajectories", 0) or 0),
                "quality_duplicate_turn_id_trajectories": int(quality.get("duplicate_turn_id_trajectories", 0) or 0),
            }
        )
    return rows


def write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else []
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(path: Path, rows: List[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Model Inventory",
        "",
        "Generated from `parsed_trajectories/` for `bash-only` and `verified`.",
        "",
        f"Total models: {len(rows)}",
        "",
        "| subset | model_directory | agent_framework | llm_family | llm_series | model_name_normalized | model_variant_tag | research_tier | validation_issue_count | quality_unknown_rate | total_trajectories |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['subset']} | {row['model_directory']} | {row['agent_framework']} | {row['llm_family']} | {row['llm_series']} | {row['model_name_normalized']} | {row['model_variant_tag']} | {row['research_tier']} | {row['validation_issue_count']} | {row['quality_unknown_rate']:.4f} | {row['total_trajectories']} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def slugify(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")
    return slug or "unknown"


def build_agent_rows(rows: List[Dict[str, object]]) -> List[Dict[str, object]]:
    grouped: Dict[str, List[Dict[str, object]]] = {}
    for row in rows:
        grouped.setdefault(str(row["agent_framework"]), []).append(row)

    summary_rows: List[Dict[str, object]] = []
    for agent_name, group in sorted(grouped.items()):
        models = sorted(str(row["model_directory"]) for row in group)
        llm_families = sorted({str(row["llm_family"]) for row in group})
        llm_series = sorted({str(row["llm_series"]) for row in group})
        subsets = sorted({str(row["subset"]) for row in group})
        summary_rows.append(
            {
                "agent_framework": agent_name,
                "model_count": len(group),
                "subsets": "|".join(subsets),
                "llm_families": "|".join(llm_families),
                "llm_series_count": len(llm_series),
                "model_directories": "|".join(models),
            }
        )
    return summary_rows


def write_agent_detail_files(base_dir: Path, rows: List[Dict[str, object]]) -> None:
    grouped: Dict[str, List[Dict[str, object]]] = {}
    for row in rows:
        grouped.setdefault(str(row["agent_framework"]), []).append(row)

    base_dir.mkdir(parents=True, exist_ok=True)
    for agent_name, group in sorted(grouped.items()):
        ordered = sorted(group, key=lambda row: (str(row["subset"]), str(row["model_directory"])))
        slug = slugify(agent_name)
        csv_path = base_dir / f"{slug}.csv"
        md_path = base_dir / f"{slug}.md"
        write_csv(csv_path, ordered)

        lines = [
            f"# {agent_name}",
            "",
            f"Models: {len(ordered)}",
            "",
            "| subset | agent_framework | model_directory | llm_family | llm_series | model_name_normalized | model_variant_tag | research_tier | total_trajectories |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for row in ordered:
            lines.append(
                f"| {row['subset']} | {row['agent_framework']} | {row['model_directory']} | {row['llm_family']} | {row['llm_series']} | {row['model_name_normalized']} | {row['model_variant_tag']} | {row['research_tier']} | {row['total_trajectories']} |"
            )
        md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate model inventory from parsed trajectories")
    parser.add_argument("--parsed-dir", default="parsed_trajectories", help="Path to parsed trajectories")
    parser.add_argument("--output-dir", default="results", help="Directory for inventory outputs")
    parser.add_argument("--metadata-source-csv", default=None, help="Optional inventory or configuration feature CSV to use as metadata overrides")
    args = parser.parse_args()

    metadata_source_csv = Path(args.metadata_source_csv) if args.metadata_source_csv else None
    rows = build_rows(Path(args.parsed_dir), Path(args.output_dir), metadata_source_csv=metadata_source_csv)
    rows.sort(key=lambda row: (str(row["subset"]), str(row["agent_framework"]), str(row["model_directory"])))

    output_dir = Path(args.output_dir)
    metadata_dir = output_dir / "metadata"
    metadata_dir.mkdir(parents=True, exist_ok=True)
    write_csv(metadata_dir / "model_inventory.csv", rows)
    write_markdown(metadata_dir / "MODEL_INVENTORY.md", rows)
    agent_rows = build_agent_rows(rows)
    write_csv(metadata_dir / "agent_inventory.csv", agent_rows)
    write_agent_detail_files(metadata_dir / "agent_inventory", rows)

    print(f"Generated inventory for {len(rows)} models")
    print(metadata_dir / "model_inventory.csv")
    print(metadata_dir / "MODEL_INVENTORY.md")
    print(metadata_dir / "agent_inventory.csv")
    print(metadata_dir / "agent_inventory")


if __name__ == "__main__":
    main()

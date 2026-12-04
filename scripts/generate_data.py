"""Generate the deterministic CanvasAgent instruction/program dataset."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import html
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from canvasagent.data.scene_generator import (  # noqa: E402
    generate_split_records,
    load_generation_config,
    write_jsonl,
)
from canvasagent.render.svg import render_svg  # noqa: E402
from canvasagent.schema import Program  # noqa: E402


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def split_record(
    record: dict[str, Any],
    *,
    target: bool,
) -> dict[str, Any]:
    if target:
        return {
            "case_id": record["case_id"],
            "program": record["program"],
            "ood_tags": record["ood_tags"],
        }
    return {
        "case_id": record["case_id"],
        "instruction": record["instruction"],
        "constraints": record["constraints"],
    }


def write_preview(
    records: list[dict[str, Any]],
    output_dir: Path,
    count: int,
) -> Path:
    preview_dir = output_dir / "preview"
    preview_dir.mkdir(parents=True, exist_ok=True)
    cards: list[str] = []
    for record in records[:count]:
        case_id = record["case_id"]
        program = Program.from_dict(record["program"])
        svg_name = f"{case_id}.svg"
        render_svg(program, preview_dir / svg_name)
        cards.append(
            (
                '<article class="card">'
                f'<img src="{html.escape(svg_name)}" alt="{html.escape(case_id)}">'
                f'<div class="body"><div class="id">{html.escape(case_id)}</div>'
                f'<p>{html.escape(record["instruction"])}</p></div>'
                "</article>"
            )
        )
    page = (
        """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>CanvasAgent data preview</title>
  <style>
    body{margin:0;background:#f3f6f8;color:#25333d;font-family:Segoe UI,Arial,sans-serif}
    header{padding:28px 36px;background:#17324d;color:white}
    h1{margin:0 0 8px;font-size:26px} header p{margin:0;color:#cfe0e9}
    main{display:grid;grid-template-columns:repeat(auto-fill,minmax(260px,1fr));gap:18px;padding:24px}
    .card{background:white;border:1px solid #d8e0e6;border-radius:10px;overflow:hidden;
          box-shadow:0 4px 16px rgba(23,50,77,.07)}
    .card img{display:block;width:100%;background:white;border-bottom:1px solid #e7ecef}
    .body{padding:14px 16px 16px}.id{font-size:11px;font-weight:700;color:#0e7c86;
          letter-spacing:.06em;text-transform:uppercase;margin-bottom:7px}
    p{margin:0;font-size:13px;line-height:1.55}
  </style>
</head>
<body>
  <header><h1>CanvasAgent data preview</h1>
  <p>Deterministic synthetic scenes generated from the frozen Phase 0 contract.</p></header>
  <main>"""
        + "".join(cards)
        + "</main></body></html>\n"
    )
    output = preview_dir / "index.html"
    output.write_text(page, encoding="utf-8")
    return output


def split_statistics(records: list[dict[str, Any]]) -> dict[str, Any]:
    object_counts = Counter(len(record["program"]["objects"]) for record in records)
    connection_counts = Counter(
        len(record["program"]["connections"]) for record in records
    )
    constraint_kinds = Counter(
        constraint["kind"] for record in records for constraint in record["constraints"]
    )
    instruction_lengths = [len(record["instruction"]) for record in records]
    token_lengths = [len(record["tokens"]) for record in records]
    return {
        "object_count_histogram": {
            str(key): value for key, value in sorted(object_counts.items())
        },
        "connection_count_histogram": {
            str(key): value for key, value in sorted(connection_counts.items())
        },
        "constraint_kind_histogram": dict(sorted(constraint_kinds.items())),
        "instruction_chars": {
            "mean": sum(instruction_lengths) / len(instruction_lengths),
            "min": min(instruction_lengths),
            "max": max(instruction_lengths),
        },
        "program_token_count": {
            "mean": sum(token_lengths) / len(token_lengths),
            "min": min(token_lengths),
            "max": max(token_lengths),
        },
        "ood_tag_count": sum(len(record["ood_tags"]) for record in records),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "data_splits.json",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=ROOT,
    )
    parser.add_argument("--preview-count", type=int, default=12)
    args = parser.parse_args()

    config = load_generation_config(args.config)
    output_root = args.output_root.resolve()
    seen_instructions: set[str] = set()
    seen_programs: set[str] = set()
    generated: dict[str, list[dict[str, Any]]] = {}

    for split_name in ("train", "validation", "id_test", "compositional"):
        print(f"Generating {split_name}...")
        generated[split_name] = generate_split_records(
            config,
            split_name,
            seen_instructions=seen_instructions,
            seen_programs=seen_programs,
        )

    total_records = sum(len(records) for records in generated.values())
    if len(seen_instructions) != total_records:
        raise RuntimeError("instruction uniqueness check failed")
    if len(seen_programs) != total_records:
        raise RuntimeError("program uniqueness check failed")
    heldout_pairs = {
        tuple(pair) for pair in config.compositional_holdout["unseen_shape_color_pairs"]
    }
    for split_name in ("train", "validation"):
        for record in generated[split_name]:
            pairs = {
                (obj["shape"], obj["color"]) for obj in record["program"]["objects"]
            }
            if pairs & heldout_pairs:
                raise RuntimeError(
                    f"{split_name} leaks compositional pair in " f"{record['case_id']}"
                )

    files: dict[str, Path] = {}
    for split_name in ("train", "validation"):
        split = config.splits[split_name]
        path = output_root / split["inputs"]
        write_jsonl(path, generated[split_name])
        files[f"{split_name}.inputs"] = path
        files[f"{split_name}.targets"] = path

    for split_name in ("id_test", "compositional"):
        split = config.splits[split_name]
        inputs_path = output_root / split["inputs"]
        targets_path = output_root / split["targets"]
        write_jsonl(
            inputs_path,
            (split_record(record, target=False) for record in generated[split_name]),
        )
        write_jsonl(
            targets_path,
            (split_record(record, target=True) for record in generated[split_name]),
        )
        files[f"{split_name}.inputs"] = inputs_path
        files[f"{split_name}.targets"] = targets_path

    sample_dir = output_root / "data" / "samples"
    sample_files = {
        "validation": sample_dir / "validation_20.jsonl",
        "compositional": sample_dir / "compositional_10.jsonl",
    }
    write_jsonl(
        sample_files["validation"],
        generated["validation"][:20],
    )
    write_jsonl(
        sample_files["compositional"],
        generated["compositional"][:10],
    )

    preview = write_preview(
        generated["validation"],
        output_root / "artifacts" / "generator" / "data_preview",
        max(0, args.preview_count),
    )
    manifest = {
        "dataset_version": config.dataset_version,
        "schema_version": config.schema_version,
        "generator_seed": config.generator_seed,
        "seed_policy": config.seed_policy,
        "generation_command": "python scripts/generate_data.py",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_sha256": sha256(args.config.resolve()),
        "split_counts": {name: len(records) for name, records in generated.items()},
        "statistics": {
            name: split_statistics(records) for name, records in generated.items()
        },
        "data_checks": {
            "total_records": total_records,
            "unique_instructions": len(seen_instructions),
            "unique_programs": len(seen_programs),
            "cross_split_instruction_duplicates": 0,
            "cross_split_program_duplicates": 0,
            "train_validation_compositional_pair_leaks": 0,
        },
        "files": {
            name: {
                "path": path.relative_to(output_root).as_posix(),
                "sha256": sha256(path),
                "bytes": path.stat().st_size,
            }
            for name, path in sorted(files.items())
        },
        "tracked_samples": {
            name: {
                "path": path.relative_to(output_root).as_posix(),
                "sha256": sha256(path),
                "bytes": path.stat().st_size,
            }
            for name, path in sorted(sample_files.items())
        },
        "preview": preview.relative_to(output_root).as_posix(),
    }
    manifest_path = output_root / "data" / "generated" / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest["split_counts"], indent=2))
    print(f"manifest: {manifest_path}")
    print(f"preview: {preview}")


if __name__ == "__main__":
    main()

"""Create a side-by-side target/generated gallery for the program generator."""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from canvasagent.data.constraints import evaluate_constraints  # noqa: E402
from canvasagent.generation.constrained import (  # noqa: E402
    generate_program,
    load_generator_checkpoint,
)
from canvasagent.render.svg import render_svg  # noqa: E402
from canvasagent.schema import Program  # noqa: E402
from canvasagent.training.dataset import read_jsonl  # noqa: E402


SPLIT_FILES = {
    "validation": (
        "data/generated/validation.jsonl",
        "data/generated/validation.jsonl",
    ),
    "id_test": (
        "data/generated/id_test.inputs.jsonl",
        "data/generated/id_test.targets.jsonl",
    ),
    "compositional": (
        "data/generated/compositional.inputs.jsonl",
        "data/generated/compositional.targets.jsonl",
    ),
}


def load_examples(
    split_name: str,
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    input_path, target_path = SPLIT_FILES[split_name]
    inputs = read_jsonl(ROOT / input_path)
    targets = read_jsonl(ROOT / target_path)
    targets_by_id = {record["case_id"]: record for record in targets}
    return [(record, targets_by_id[record["case_id"]]) for record in inputs]


def build_gallery(
    cards: list[str],
    *,
    title: str,
    subtitle: str,
) -> str:
    return (
        """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>"""
        + html.escape(title)
        + """</title>
  <style>
    :root{--navy:#17324d;--teal:#0e7c86;--orange:#e07a5f;--paper:#f4f7f9;
          --line:#d8e0e6;--text:#25333d}
    *{box-sizing:border-box} body{margin:0;background:var(--paper);color:var(--text);
      font-family:Segoe UI,Arial,sans-serif}
    header{padding:30px 38px;background:var(--navy);color:white}
    h1{margin:0 0 9px;font-size:30px} header p{margin:0;color:#cfe0e9;max-width:900px}
    main{display:grid;grid-template-columns:repeat(auto-fit,minmax(430px,1fr));
      gap:20px;padding:24px}
    .card{background:white;border:1px solid var(--line);border-radius:12px;
      box-shadow:0 8px 24px rgba(23,50,77,.08);overflow:hidden}
    .card-head{display:flex;justify-content:space-between;gap:12px;align-items:center;
      padding:14px 18px;border-bottom:1px solid #e6ecef}
    .case-id{font-size:11px;letter-spacing:.08em;text-transform:uppercase;
      color:var(--teal);font-weight:700}
    .badge{font-size:11px;font-weight:700;border-radius:999px;padding:4px 9px}
    .pass{background:#e6f5ec;color:#27794b}.fail{background:#fcebe6;color:#a9472f}
    .images{display:grid;grid-template-columns:1fr 1fr;background:#e9eef1;gap:1px}
    .image-cell{background:white;padding:12px}.image-cell img{width:100%;display:block}
    .image-label{padding:9px 18px 0;font-size:11px;color:#647480;font-weight:700;
      text-transform:uppercase;letter-spacing:.06em}
    .instruction{margin:0;padding:12px 18px 4px;font-size:13px;line-height:1.58}
    .checks{padding:8px 18px 18px;display:grid;grid-template-columns:1fr 1fr;gap:6px}
    .check{font-size:11px;padding:5px 7px;border-radius:5px;background:#f5f7f8}
    .check.pass{color:#27794b}.check.fail{color:#a9472f;background:#fff3ef}
  </style>
</head>
<body>
  <header><h1>"""
        + html.escape(title)
        + "</h1><p>"
        + html.escape(subtitle)
        + "</p></header><main>"
        + "".join(cards)
        + "</main></body></html>\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=ROOT / "checkpoints" / "generator" / "best.pt",
    )
    parser.add_argument(
        "--split",
        choices=sorted(SPLIT_FILES),
        default="validation",
    )
    parser.add_argument("--limit", type=int, default=12)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "artifacts" / "generator" / "gallery",
    )
    args = parser.parse_args()

    model, vocabulary, checkpoint = load_generator_checkpoint(
        args.checkpoint,
        device=args.device,
    )
    examples = load_examples(args.split)[: args.limit]
    output_dir = args.output_dir
    target_dir = output_dir / "target"
    generated_dir = output_dir / "generated"
    target_dir.mkdir(parents=True, exist_ok=True)
    generated_dir.mkdir(parents=True, exist_ok=True)

    cards: list[str] = []
    summary: list[dict[str, Any]] = []
    for input_record, target_record in examples:
        result = generate_program(
            model,
            vocabulary,
            input_record["instruction"],
            device=args.device,
            temperature=0.0,
        )
        target_program = Program.from_dict(target_record["program"])
        target_path = target_dir / f"{input_record['case_id']}.svg"
        render_svg(target_program, target_path)

        checks: list[dict[str, Any]] = []
        all_satisfied = False
        generated_relative = ""
        if result.program is not None:
            generated_path = generated_dir / f"{input_record['case_id']}.svg"
            render_svg(result.program, generated_path)
            generated_relative = (Path("generated") / generated_path.name).as_posix()
            checked = evaluate_constraints(
                result.program,
                input_record["constraints"],
            )
            checks = [item.to_dict() for item in checked]
            all_satisfied = all(item.satisfied for item in checked)

        badge_class = "pass" if all_satisfied else "fail"
        generated_image = (
            f'<img src="{html.escape(generated_relative)}" alt="generated">'
            if generated_relative
            else '<div class="image-label">invalid program</div>'
        )
        check_html = "".join(
            (
                f'<div class="check {"pass" if item["satisfied"] else "fail"}">'
                f'{"PASS" if item["satisfied"] else "FAIL"} · '
                f'{html.escape(item["constraint_id"])}</div>'
            )
            for item in checks
        )
        cards.append(
            (
                '<article class="card">'
                '<div class="card-head">'
                f'<span class="case-id">{html.escape(input_record["case_id"])}</span>'
                f'<span class="badge {badge_class}">'
                f'{"ALL CONSTRAINTS" if all_satisfied else "NEEDS WORK"}</span></div>'
                '<div class="image-label">Target</div>'
                '<div class="images"><div class="image-cell">'
                f'<img src="{html.escape((Path("target") / target_path.name).as_posix())}" '
                'alt="target"></div>'
                '<div class="image-cell">'
                f"{generated_image}</div></div>"
                f'<p class="instruction">{html.escape(input_record["instruction"])}</p>'
                f'<div class="checks">{check_html}</div>'
                "</article>"
            )
        )
        summary.append(
            {
                "case_id": input_record["case_id"],
                "valid": result.valid,
                "all_constraints": all_satisfied,
                "checks": checks,
                "generated_tokens": list(result.tokens),
            }
        )

    page = build_gallery(
        cards,
        title="CanvasAgent generator gallery",
        subtitle=(
            f"{args.split} examples · checkpoint epoch "
            f"{checkpoint['epoch']} · validation loss "
            f"{checkpoint['val_loss']:.4f}"
        ),
    )
    index_path = output_dir / "index.html"
    index_path.write_text(page, encoding="utf-8")
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(index_path)


if __name__ == "__main__":
    main()

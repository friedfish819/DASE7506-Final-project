"""Visualize verifier probabilities, attention, and negative examples."""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
from PIL import Image
import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from canvasagent.training.dataset import read_jsonl  # noqa: E402
from canvasagent.verifier.calibration import sigmoid  # noqa: E402
from canvasagent.verifier.checkpoint import load_verifier_checkpoint  # noqa: E402
from canvasagent.verifier.dataset import VerifierDataset  # noqa: E402
from canvasagent.vision.raster import (  # noqa: E402
    overlay_heatmap,
    render_rgb,
)


SPLIT_PATHS = {
    "validation": (
        "data/generated/validation.jsonl",
        "data/generated/validation.jsonl",
        7506002,
    ),
    "id_test": (
        "data/generated/id_test.inputs.jsonl",
        "data/generated/id_test.targets.jsonl",
        7506003,
    ),
    "compositional": (
        "data/generated/compositional.inputs.jsonl",
        "data/generated/compositional.targets.jsonl",
        7506004,
    ),
}


def load_split(name: str) -> list[dict[str, Any]]:
    input_path, target_path, _ = SPLIT_PATHS[name]
    inputs = read_jsonl(ROOT / input_path)
    if input_path == target_path:
        return inputs
    targets = read_jsonl(ROOT / target_path)
    targets_by_id = {record["case_id"]: record for record in targets}
    return [
        {
            **record,
            "program": targets_by_id[record["case_id"]]["program"],
            "ood_tags": targets_by_id[record["case_id"]]["ood_tags"],
        }
        for record in inputs
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=ROOT / "checkpoints" / "verifier" / "best.pt",
    )
    parser.add_argument(
        "--calibration",
        type=Path,
        default=ROOT / "checkpoints" / "verifier" / "calibration.json",
    )
    parser.add_argument(
        "--split",
        choices=sorted(SPLIT_PATHS),
        default="validation",
    )
    parser.add_argument("--limit", type=int, default=12)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "artifacts" / "verifier" / "gallery",
    )
    args = parser.parse_args()

    model, vocabulary, checkpoint = load_verifier_checkpoint(
        args.checkpoint,
        device=args.device,
    )
    temperature = float(
        json.loads(args.calibration.read_text(encoding="utf-8"))["temperature"]
    )
    records = load_split(args.split)
    _, _, split_seed = SPLIT_PATHS[args.split]
    dataset = VerifierDataset(
        records,
        vocabulary,
        split_seed=split_seed,
        image_size=model.config.image_size,
        max_text_len=model.config.max_text_len,
        include_negative=True,
    )

    selected_indices: list[int] = []
    for record_index in range((args.limit + 1) // 2):
        selected_indices.extend([record_index * 2, record_index * 2 + 1])
    selected_indices = selected_indices[: args.limit]

    output_dir = args.output_dir
    image_dir = output_dir / "images"
    heatmap_dir = output_dir / "heatmaps"
    image_dir.mkdir(parents=True, exist_ok=True)
    heatmap_dir.mkdir(parents=True, exist_ok=True)
    cards = []
    summary = []

    with torch.inference_mode():
        for sample_index in selected_indices:
            example = dataset[sample_index]
            text_ids = example["text_ids"].unsqueeze(0).to(args.device)
            outputs = model(
                example["image"].unsqueeze(0).to(args.device),
                text_ids,
                torch.ones_like(text_ids, dtype=torch.bool),
                example["constraint_features"].to(args.device),
                torch.zeros(
                    example["constraint_features"].shape[0],
                    dtype=torch.long,
                    device=args.device,
                ),
            )
            probabilities = sigmoid(outputs["logits"].cpu().numpy() / temperature)
            labels = example["labels"].numpy()
            attention = outputs["attention"].cpu().numpy()[0, 0]
            constraint_ids = example["constraint_ids"]
            candidate_indices = [
                index for index, value in enumerate(labels.tolist()) if value == 0
            ]
            if not candidate_indices:
                candidate_indices = list(range(len(constraint_ids)))
            focus_index = min(
                candidate_indices,
                key=lambda index: float(probabilities[index]),
            )

            image = render_rgb(
                example["current_program"],
                size=model.config.image_size,
            )
            image_name = f"{example['sample_id'].replace(':', '_')}.png"
            image_path = image_dir / image_name
            Image.fromarray(image).save(image_path)
            heatmap_path = heatmap_dir / image_name
            overlay_heatmap(image, attention).save(heatmap_path)

            rows = "".join(
                (
                    '<div class="constraint">'
                    f'<div class="constraint-name">{html.escape(constraint_id)}</div>'
                    f'<div class="bar"><span style="width:{probability * 100:.1f}%"></span></div>'
                    f'<div class="number">{probability:.3f}</div>'
                    f'<div class="truth {"true" if label else "false"}">'
                    f'{"TRUE" if label else "FALSE"}</div>'
                    "</div>"
                )
                for constraint_id, probability, label in (
                    zip(
                        constraint_ids,
                        probabilities.tolist(),
                        labels.tolist(),
                        strict=True,
                    )
                )
            )
            predicted_all = bool(np.all(probabilities >= 0.5))
            true_all = bool(np.all(labels >= 0.5))
            badge_class = "pass" if predicted_all == true_all else "fail"
            cards.append(
                (
                    '<article class="card">'
                    '<div class="head">'
                    f'<div><div class="id">{html.escape(example["sample_id"])}</div>'
                    f'<div class="meta">{"targeted negative" if example["is_negative"] else "positive"}'
                    f' · changed: {html.escape(str(example["changed_kind"] or "none"))}</div></div>'
                    f'<div class="badge {badge_class}">'
                    f"predicted all={predicted_all} · true all={true_all}</div></div>"
                    '<div class="visuals">'
                    f'<figure><img src="images/{html.escape(image_name)}" alt="input">'
                    "<figcaption>Rendered program</figcaption></figure>"
                    f'<figure><img src="heatmaps/{html.escape(image_name)}" alt="heatmap">'
                    f"<figcaption>Attention for {html.escape(constraint_ids[focus_index])}</figcaption></figure>"
                    "</div>"
                    f'<div class="constraints">{rows}</div>'
                    "</article>"
                )
            )
            summary.append(
                {
                    "sample_id": example["sample_id"],
                    "case_id": example["case_id"],
                    "is_negative": example["is_negative"],
                    "changed_kind": example["changed_kind"],
                    "focus_constraint": constraint_ids[focus_index],
                    "focus_probability": float(probabilities[focus_index]),
                    "predicted_all_satisfied": predicted_all,
                    "true_all_satisfied": true_all,
                }
            )

    page = (
        """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>CanvasAgent verifier gallery</title>
  <style>
    :root{--navy:#17324d;--teal:#0e7c86;--orange:#e07a5f;--paper:#f4f7f9;
          --line:#d8e0e6;--text:#25333d}
    *{box-sizing:border-box} body{margin:0;background:var(--paper);color:var(--text);
      font-family:Segoe UI,Arial,sans-serif}
    header{padding:30px 38px;background:var(--navy);color:white}
    h1{margin:0 0 8px;font-size:30px} header p{margin:0;color:#cfe0e9}
    main{display:grid;grid-template-columns:repeat(auto-fit,minmax(460px,1fr));
      gap:20px;padding:24px}
    .card{background:white;border:1px solid var(--line);border-radius:12px;overflow:hidden;
      box-shadow:0 8px 24px rgba(23,50,77,.08)}
    .head{display:flex;justify-content:space-between;gap:12px;align-items:center;padding:14px 18px;
      border-bottom:1px solid #e6ecef}.id{color:var(--teal);font-size:12px;font-weight:700}
    .meta{margin-top:4px;color:#647480;font-size:11px}.badge{padding:5px 9px;border-radius:999px;
      font-size:11px;font-weight:700}.pass{background:#e6f5ec;color:#27794b}
    .fail{background:#fcebe6;color:#a9472f}.visuals{display:grid;grid-template-columns:1fr 1fr;
      gap:1px;background:#e6ecef}figure{margin:0;background:white;padding:12px}
    figure img{width:100%;display:block}figcaption{text-align:center;color:#647480;
      font-size:11px;padding-top:7px}.constraints{padding:12px 16px 18px}
    .constraint{display:grid;grid-template-columns:minmax(150px,1.8fr) minmax(80px,1fr) 44px 48px;
      gap:9px;align-items:center;padding:4px 0;font-size:11px}.constraint-name{overflow-wrap:anywhere}
    .bar{height:7px;background:#e8edf0;border-radius:999px;overflow:hidden}
    .bar span{display:block;height:100%;background:var(--teal)}
    .number{text-align:right;font-variant-numeric:tabular-nums}
    .truth{text-align:center;border-radius:4px;padding:3px;font-weight:700}
    .truth.true{background:#edf7f1;color:#27794b}.truth.false{background:#fff0eb;color:#a9472f}
  </style>
</head>
<body>
  <header><h1>CanvasAgent visual verifier</h1>
  <p>Per-constraint probabilities and attention for positive and targeted-negative scenes.</p>
  </header><main>"""
        + "".join(cards)
        + "</main></body></html>\n"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "index.html").write_text(page, encoding="utf-8")
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(output_dir / "index.html")


if __name__ == "__main__":
    main()

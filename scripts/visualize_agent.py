"""Build a replay gallery for generator -> verifier -> revision traces."""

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

from canvasagent.agent.controller import AgentConfig, CanvasAgent  # noqa: E402
from canvasagent.data.constraints import evaluate_constraints  # noqa: E402
from canvasagent.render.svg import render_svg  # noqa: E402
from canvasagent.schema import Program  # noqa: E402
from canvasagent.training.dataset import read_jsonl  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="validation", choices=["validation"])
    parser.add_argument("--scan", type=int, default=80)
    parser.add_argument("--limit", type=int, default=12)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "artifacts" / "agent" / "gallery",
    )
    args = parser.parse_args()

    agent = CanvasAgent(
        generator_checkpoint=ROOT / "checkpoints" / "generator" / "best.pt",
        verifier_checkpoint=ROOT / "checkpoints" / "verifier" / "best.pt",
        verifier_calibration=ROOT / "checkpoints" / "verifier" / "calibration.json",
        reviser_checkpoint=ROOT / "checkpoints" / "reviser" / "best.pt",
        config=AgentConfig(),
        device=args.device,
    )
    records = read_jsonl(ROOT / "data" / "generated" / "validation.jsonl")[: args.scan]
    output_dir = args.output_dir
    image_dir = output_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    chosen: list[tuple[dict[str, Any], Any]] = []
    for record in records:
        result = agent.run(
            case_id=record["case_id"],
            instruction=record["instruction"],
            constraints=record["constraints"],
        )
        edited = any(
            step.accepted and step.selected_action is not None for step in result.steps
        )
        if edited or len(chosen) < 4:
            chosen.append((record, result))
        if len(chosen) >= args.limit:
            break

    cards = []
    summary = []
    for record, result in chosen:
        target = Program.from_dict(record["program"])
        target_path = image_dir / f"{result.case_id}_target.svg"
        render_svg(target, target_path)
        step_cards = []
        for step in result.steps:
            step_path = image_dir / f"{result.case_id}_step_{step.step:02d}.svg"
            render_svg(step.program, step_path)
            action_text = "initial generation"
            if step.selected_action is not None:
                action_text = (
                    f"{step.selected_action.op.value} · "
                    f"pred gain {step.predicted_gain:.3f}"
                )
            elif step.stop_reason:
                action_text = f"stop · {step.stop_reason}"
            probabilities = [
                float(
                    check.evidence.get(
                        "probability_satisfied",
                        check.confidence,
                    )
                    if check.evidence is not None
                    else check.confidence
                )
                for check in step.verification.constraints
            ]
            step_cards.append(
                (
                    '<div class="step">'
                    f'<img src="images/{html.escape(step_path.name)}" alt="step">'
                    f'<div class="step-label">Step {step.step}</div>'
                    f'<div class="step-action">{html.escape(action_text)}</div>'
                    f'<div class="step-score">verifier '
                    f"{step.verification.global_score:.3f} · min "
                    f"{min(probabilities):.3f}</div>"
                    "</div>"
                )
            )
        initial_program = result.generation.program
        if initial_program is None:
            continue
        initial_checks = evaluate_constraints(initial_program, record["constraints"])
        final_checks = evaluate_constraints(
            result.final_program,
            record["constraints"],
        )
        initial_ok = all(check.satisfied for check in initial_checks)
        final_ok = all(check.satisfied for check in final_checks)
        badge_class = "pass" if final_ok else "fail"
        cards.append(
            (
                '<article class="card">'
                '<div class="head">'
                f'<div><div class="id">{html.escape(result.case_id)}</div>'
                f'<div class="meta">initial all={initial_ok} → final all={final_ok}'
                f" · verification calls={result.verification_calls}</div></div>"
                f'<span class="badge {badge_class}">'
                f'{"RESOLVED" if final_ok else "UNRESOLVED"}</span></div>'
                f'<p class="instruction">{html.escape(result.instruction)}</p>'
                '<div class="target"><span>Target reference</span>'
                f'<img src="images/{html.escape(target_path.name)}" alt="target"></div>'
                f'<div class="steps">{"".join(step_cards)}</div>'
                "</article>"
            )
        )
        summary.append(
            {
                "case_id": result.case_id,
                "initial_all_satisfied": initial_ok,
                "final_all_satisfied": final_ok,
                "edits": [
                    step.selected_action.to_dict()
                    for step in result.steps
                    if step.selected_action is not None
                ],
                "verification_calls": result.verification_calls,
            }
        )

    page = (
        """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>CanvasAgent closed-loop replay</title>
  <style>
    :root{--navy:#17324d;--teal:#0e7c86;--orange:#e07a5f;--paper:#f4f7f9;
          --line:#d8e0e6;--text:#25333d}
    *{box-sizing:border-box} body{margin:0;background:var(--paper);color:var(--text);
      font-family:Segoe UI,Arial,sans-serif}
    header{padding:30px 38px;background:var(--navy);color:white}
    h1{margin:0 0 8px;font-size:30px}header p{margin:0;color:#cfe0e9}
    main{display:grid;grid-template-columns:repeat(auto-fit,minmax(520px,1fr));gap:20px;padding:24px}
    .card{background:white;border:1px solid var(--line);border-radius:12px;overflow:hidden;
      box-shadow:0 8px 24px rgba(23,50,77,.08)}
    .head{display:flex;justify-content:space-between;gap:12px;align-items:center;
      padding:14px 18px;border-bottom:1px solid #e6ecef}.id{font-weight:700;color:var(--teal)}
    .meta{margin-top:4px;color:#647480;font-size:11px}.badge{border-radius:999px;
      padding:5px 9px;font-size:11px;font-weight:700}.pass{background:#e6f5ec;color:#27794b}
    .fail{background:#fcebe6;color:#a9472f}
    .instruction{margin:0;padding:12px 18px;font-size:13px;line-height:1.55}
    .target{display:flex;gap:14px;align-items:center;padding:0 18px 12px;color:#647480;
      font-size:11px}.target img{width:74px;height:74px;border:1px solid var(--line);border-radius:8px}
    .steps{display:flex;gap:1px;background:#e6ecef;overflow-x:auto}
    .step{flex:1 0 155px;background:white;padding:10px}.step img{width:100%;display:block}
    .step-label{font-size:11px;font-weight:700;color:var(--orange);margin-top:6px}
    .step-action{font-size:11px;line-height:1.35;margin-top:3px}
    .step-score{font-size:10px;color:#647480;margin-top:3px}
  </style>
</head>
<body>
  <header><h1>CanvasAgent closed-loop replay</h1>
  <p>Initial generation, verifier feedback, learned edit selection, and final result.</p>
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

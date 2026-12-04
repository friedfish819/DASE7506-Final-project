"""Generate one program from a natural-language drawing instruction."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from canvasagent.generation.constrained import (  # noqa: E402
    generate_program,
    load_generator_checkpoint,
)
from canvasagent.render.svg import render_svg  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--instruction", required=True)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=ROOT / "checkpoints" / "generator" / "best.pt",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--svg-output", type=Path)
    args = parser.parse_args()

    model, vocabulary, _ = load_generator_checkpoint(
        args.checkpoint,
        device=args.device,
    )
    result = generate_program(
        model,
        vocabulary,
        args.instruction,
        device=args.device,
        temperature=args.temperature,
        top_p=args.top_p,
    )
    if args.svg_output is not None and result.program is not None:
        render_svg(result.program, args.svg_output)
    print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

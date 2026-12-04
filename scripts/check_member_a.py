"""One-command acceptance check for Member A's generator deliverable."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time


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


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_tests() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "unittest",
            "discover",
            "-s",
            "tests",
            "-q",
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
    )
    if result.returncode != 0:
        sys.stderr.write(result.stdout)
        sys.stderr.write(result.stderr)
        raise SystemExit("unit tests failed")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=ROOT / "checkpoints" / "generator" / "best.pt",
    )
    parser.add_argument("--limit", type=int, default=20)
    args = parser.parse_args()

    run_tests()
    manifest_path = ROOT / "data" / "generated" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_counts = {
        "train": 24000,
        "validation": 2500,
        "id_test": 2500,
        "compositional": 1000,
    }
    if manifest["split_counts"] != expected_counts:
        raise SystemExit("generated data manifest counts do not match")

    model, vocabulary, checkpoint = load_generator_checkpoint(args.checkpoint)
    records = read_jsonl(ROOT / "data/generated/validation.jsonl")[: args.limit]
    started = time.perf_counter()
    valid = 0
    all_constraints = 0
    first_artifacts = None
    for record in records:
        result = generate_program(
            model,
            vocabulary,
            record["instruction"],
            device="cpu",
        )
        if result.program is None:
            continue
        valid += 1
        checked = evaluate_constraints(result.program, record["constraints"])
        all_constraints += int(all(item.satisfied for item in checked))
        if first_artifacts is None:
            output_dir = ROOT / "artifacts" / "generator" / "member_a_check"
            output_dir.mkdir(parents=True, exist_ok=True)
            target = Program.from_dict(record["program"])
            render_svg(target, output_dir / "target.svg")
            render_svg(result.program, output_dir / "generated.svg")
            first_artifacts = {
                "target_svg": str((output_dir / "target.svg").relative_to(ROOT)),
                "generated_svg": str((output_dir / "generated.svg").relative_to(ROOT)),
                "constraint_checks": [item.to_dict() for item in checked],
            }

    report = {
        "status": "pass",
        "checkpoint": str(args.checkpoint.relative_to(ROOT)),
        "checkpoint_sha256": sha256(args.checkpoint),
        "checkpoint_epoch": checkpoint["epoch"],
        "checkpoint_validation_loss": checkpoint["val_loss"],
        "vocabulary_size": len(vocabulary),
        "sample_count": len(records),
        "valid_program_rate": valid / len(records),
        "all_constraints_rate": all_constraints / len(records),
        "elapsed_seconds": time.perf_counter() - started,
        "first_case_artifacts": first_artifacts,
        "data_manifest": str(manifest_path.relative_to(ROOT)),
        "data_manifest_sha256": sha256(manifest_path),
    }
    report_path = ROOT / "artifacts" / "generator" / "member_a_report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

"""One-command acceptance check for Member C's closed-loop agent."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run(command: list[str], env: dict[str, str]) -> None:
    result = subprocess.run(
        command,
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
    )
    if result.returncode != 0:
        sys.stderr.write(result.stdout)
        sys.stderr.write(result.stderr)
        raise SystemExit(f"command failed: {' '.join(command)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=100)
    args = parser.parse_args()
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT)
    env["PYTHONUTF8"] = "1"
    run(
        [
            sys.executable,
            "-m",
            "unittest",
            "discover",
            "-s",
            "tests",
            "-q",
        ],
        env,
    )
    evaluation_path = ROOT / "artifacts" / "agent" / "member_c_smoke.json"
    run(
        [
            sys.executable,
            "scripts/evaluate_agent.py",
            "--split",
            "validation",
            "--limit",
            str(args.limit),
            "--output",
            str(evaluation_path),
        ],
        env,
    )
    run(
        [
            sys.executable,
            "scripts/visualize_agent.py",
            "--limit",
            "12",
        ],
        env,
    )
    run([sys.executable, "scripts/build_demo.py"], env)
    run([sys.executable, "scripts/check_interactive_demo.py"], env)
    evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
    checkpoint = ROOT / "checkpoints" / "reviser" / "best.pt"
    report = {
        "status": "pass",
        "reviser_checkpoint": checkpoint.relative_to(ROOT).as_posix(),
        "reviser_checkpoint_sha256": sha256(checkpoint),
        "agent_config": {
            "max_edits": 3,
            "max_candidate_attempts": 2,
            "max_candidates": 24,
            "stop_confidence": 0.99,
            "min_predicted_gain": 0.3,
            "require_verifier_improvement": True,
        },
        "smoke_evaluation": {
            key: value for key, value in evaluation.items() if key != "predictions"
        },
        "replay_gallery": (ROOT / "artifacts" / "agent" / "gallery" / "index.html")
        .relative_to(ROOT)
        .as_posix(),
        "unified_demo": "index.html",
        "interactive_demo_check": "artifacts/demo/interactive_check.json",
        "evaluation_path": evaluation_path.relative_to(ROOT).as_posix(),
    }
    report_path = ROOT / "artifacts" / "agent" / "member_c_report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

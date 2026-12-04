"""One-command acceptance check for Member B's visual verifier."""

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


def run(command: list[str], *, env: dict[str, str] | None = None) -> None:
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
    parser.add_argument("--limit-records", type=int, default=50)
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
        env=env,
    )

    smoke_path = ROOT / "artifacts" / "verifier" / "member_b_smoke.json"
    run(
        [
            sys.executable,
            "scripts/evaluate_verifier.py",
            "--split",
            "validation",
            "--limit-records",
            str(args.limit_records),
            "--output",
            str(smoke_path),
        ],
        env=env,
    )
    run(
        [
            sys.executable,
            "scripts/visualize_verifier.py",
            "--split",
            "validation",
            "--limit",
            "4",
        ],
        env=env,
    )
    evaluation = json.loads(smoke_path.read_text(encoding="utf-8"))
    checkpoint = ROOT / "checkpoints" / "verifier" / "best.pt"
    calibration = ROOT / "checkpoints" / "verifier" / "calibration.json"
    report = {
        "status": "pass",
        "checkpoint": checkpoint.relative_to(ROOT).as_posix(),
        "checkpoint_sha256": sha256(checkpoint),
        "calibration": json.loads(calibration.read_text(encoding="utf-8")),
        "smoke_evaluation": {
            key: value for key, value in evaluation.items() if key != "predictions"
        },
        "smoke_artifact": smoke_path.relative_to(ROOT).as_posix(),
        "gallery": (ROOT / "artifacts" / "verifier" / "gallery" / "index.html")
        .relative_to(ROOT)
        .as_posix(),
    }
    report_path = ROOT / "artifacts" / "verifier" / "member_b_report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

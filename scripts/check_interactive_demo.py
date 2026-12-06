"""Start the local demo, verify its HTTP API, and write an acceptance report."""

from __future__ import annotations

import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def request_json(
    url: str,
    *,
    payload: object | None = None,
) -> tuple[int, dict]:
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    request = Request(url, data=data, headers=headers)
    try:
        with urlopen(request, timeout=120) as response:
            return response.status, json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        return error.code, json.loads(error.read().decode("utf-8"))


def main() -> None:
    port = free_port()
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT)
    env["PYTHONUTF8"] = "1"
    process = subprocess.Popen(
        [
            sys.executable,
            "scripts/run_demo_server.py",
            "--port",
            str(port),
        ],
        cwd=ROOT,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    base = f"http://127.0.0.1:{port}"
    try:
        for _ in range(60):
            try:
                status, health = request_json(base + "/api/health")
                if status == 200 and health.get("ok"):
                    break
            except OSError:
                time.sleep(0.25)
        else:
            raise RuntimeError("demo server did not become healthy")

        with urlopen(base + "/", timeout=10) as response:
            page = response.read().decode("utf-8")
        if "Scene description" not in page:
            raise RuntimeError("interactive page did not load")

        with urlopen(base + "/index.html", timeout=10) as response:
            static_page = response.read().decode("utf-8")
        if "CanvasAgent" not in static_page or "Open full replay" not in static_page:
            raise RuntimeError("static showcase homepage did not load")
        if "fetch(" in static_page or "/api/" in static_page:
            raise RuntimeError("static showcase homepage depends on the backend")

        _, examples = request_json(base + "/api/examples")
        instruction = examples["examples"][0]["instruction"]
        status, parsed = request_json(
            base + "/api/parse",
            payload={"instruction": instruction},
        )
        if status != 200 or not parsed.get("ok"):
            raise RuntimeError("demo parser endpoint failed")

        status, result = request_json(
            base + "/api/run",
            payload={"instruction": instruction},
        )
        if status != 200 or not result.get("ok"):
            raise RuntimeError("demo run endpoint failed")
        if "<svg" not in result["initial"]["svg"]:
            raise RuntimeError("initial dynamic SVG missing")
        if "<svg" not in result["final"]["svg"]:
            raise RuntimeError("final dynamic SVG missing")
        if not result["final"]["audit"]["all_satisfied"]:
            raise RuntimeError("selected demo example did not finish successfully")

        status, invalid = request_json(
            base + "/api/run",
            payload={"instruction": "Draw a beautiful landscape."},
        )
        if status != 400 or invalid.get("ok"):
            raise RuntimeError("invalid prompt did not return a structured error")
        invalid_prompt_status = status

        status, invalid_json = request_json(
            base + "/api/run",
            payload=[],
        )
        if status != 400 or invalid_json.get("ok"):
            raise RuntimeError("non-object JSON did not return a structured error")

        over_budget_instruction = (
            "Draw exactly 3 objects on a nine by nine grid. "
            "Object 1 is a red circle at x 0, y 0, size 1. "
            "Object 2 is a blue square at x 2, y 2, size 1. "
            "Object 3 is a green triangle at x 4, y 4, size 1. "
            "Connect object 1 to object 2 with a red arrow. "
            "Connect object 2 to object 3 with a blue line. "
            "Connect object 1 to object 3 with a green line."
        )
        status, over_budget = request_json(
            base + "/api/run",
            payload={"instruction": over_budget_instruction},
        )
        if status != 400 or "at most 2 connections" not in str(
            over_budget.get("error", "")
        ):
            raise RuntimeError("over-budget connection prompt was not rejected clearly")

        report = {
            "status": "pass",
            "port": port,
            "page_loaded": True,
            "static_homepage_loaded": True,
            "static_homepage_is_backend_independent": True,
            "constraint_count": len(parsed["constraints"]),
            "run": {
                "case_id": result["case_id"],
                "initial_all_satisfied": result["initial"]["audit"]["all_satisfied"],
                "final_all_satisfied": result["final"]["audit"]["all_satisfied"],
                "accepted_edits": result["metrics"]["accepted_edits"],
                "verification_calls": result["metrics"]["verification_calls"],
                "elapsed_seconds": result["metrics"]["elapsed_seconds"],
                "steps": len(result["steps"]),
            },
            "invalid_prompt_status": invalid_prompt_status,
            "invalid_prompt_error": invalid.get("error"),
            "invalid_json_status": 400,
            "invalid_json_error": invalid_json.get("error"),
            "over_budget_status": status,
            "over_budget_error": over_budget.get("error"),
        }
        output = ROOT / "artifacts" / "demo" / "interactive_check.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
    finally:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)


if __name__ == "__main__":
    main()

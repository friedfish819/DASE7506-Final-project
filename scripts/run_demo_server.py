"""Local web server for interactive CanvasAgent generation."""

from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
import sys
import threading
import time
import traceback
import uuid


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from canvasagent.agent.controller import AgentConfig, CanvasAgent  # noqa: E402
from canvasagent.data.constraints import evaluate_constraints  # noqa: E402
from canvasagent.language.instruction_parser import (  # noqa: E402
    InstructionParseError,
    parse_instruction,
)
from canvasagent.render.svg import render_svg  # noqa: E402


EXAMPLES = [
    {
        "name": "Three objects · repair connections",
        "instruction": (
            "Place exactly 3 objects on the nine by nine canvas. "
            "The blue star for object 1 is at x 2, y 0, size 2. "
            "The blue circle for object 2 is at x 0, y 8, size 1. "
            "Object 3: red triangle, x 2, y 2, size 1. "
            "Object 3 is above object 2. "
            "Connect object 1 to object 2 with a yellow line."
        ),
    },
    {
        "name": "Four objects · two connection repairs",
        "instruction": (
            "Place exactly 4 objects on the nine by nine canvas. "
            "The green star for object 1 is at x 0, y 6, size 1. "
            "Object 2 is a blue circle at x 6, y 3, size 1. "
            "Object 3: red square, x 7, y 4, size 1. "
            "The yellow triangle for object 4 is at x 2, y 0, size 1. "
            "Object 2 is below object 4. "
            "Draw a red line from object 2 to object 3. "
            "Draw a green line from object 1 to object 2."
        ),
    },
    {
        "name": "Three objects · spatial relation",
        "instruction": (
            "Place exactly 3 objects on the nine by nine canvas. "
            "The green triangle for object 1 is at x 7, y 2, size 1. "
            "Object 2 is a red circle at x 7, y 1, size 1. "
            "Object 3 is a blue star at x 7, y 7, size 2. "
            "Object 2 is above object 1. "
            "Connect object 2 to object 3 with a red line."
        ),
    },
]

MAX_INTERACTIVE_CONNECTIONS = 2


def verification_payload(verification) -> dict:
    constraints = []
    for check in verification.constraints:
        probability = float(
            check.evidence.get(
                "probability_satisfied",
                check.confidence,
            )
            if check.evidence is not None
            else check.confidence
        )
        constraints.append(
            {
                "constraint_id": check.constraint_id,
                "kind": check.kind.value,
                "satisfied": check.satisfied,
                "confidence": check.confidence,
                "probability_satisfied": probability,
                "object_ids": list(check.object_ids),
                "relation_ids": list(check.relation_ids),
            }
        )
    return {
        "global_score": verification.global_score,
        "calibrated": verification.calibrated,
        "constraints": constraints,
    }


def audit_payload(program, constraints: tuple[dict, ...]) -> dict:
    checks = evaluate_constraints(program, list(constraints))
    satisfied = sum(check.satisfied for check in checks)
    return {
        "all_satisfied": all(check.satisfied for check in checks),
        "constraint_accuracy": satisfied / len(checks),
        "checks": [check.to_dict() for check in checks],
    }


def validate_inference_budget(parsed, agent: CanvasAgent) -> None:
    connection_count = sum(
        constraint["kind"] == "connection" for constraint in parsed.constraints
    )
    if connection_count > MAX_INTERACTIVE_CONNECTIONS:
        raise ValueError(
            "the frozen interactive checkpoint supports at most "
            f"{MAX_INTERACTIVE_CONNECTIONS} connections"
        )

    object_count = next(
        int(constraint["arguments"]["equals"])
        for constraint in parsed.constraints
        if constraint["kind"] == "object_count"
    )
    prompt_tokens = len(agent.generator_vocabulary.encode_text(parsed.instruction)) + 2
    required_program_tokens = object_count * 6 + connection_count * 5 + 1
    if prompt_tokens + required_program_tokens > agent.generator.config.max_seq_len:
        raise ValueError(
            "prompt and required program exceed the generator context window "
            f"({agent.generator.config.max_seq_len} tokens)"
        )


class CanvasAgentService:
    def __init__(self, device: str):
        self.device = device
        self._agent: CanvasAgent | None = None
        self._lock = threading.Lock()
        self._run_lock = threading.Lock()

    def agent(self) -> CanvasAgent:
        if self._agent is None:
            with self._lock:
                if self._agent is None:
                    self._agent = CanvasAgent(
                        generator_checkpoint=ROOT
                        / "checkpoints"
                        / "generator"
                        / "best.pt",
                        verifier_checkpoint=ROOT
                        / "checkpoints"
                        / "verifier"
                        / "best.pt",
                        verifier_calibration=ROOT
                        / "checkpoints"
                        / "verifier"
                        / "calibration.json",
                        reviser_checkpoint=ROOT / "checkpoints" / "reviser" / "best.pt",
                        config=AgentConfig(),
                        device=self.device,
                    )
        return self._agent

    @property
    def loaded(self) -> bool:
        return self._agent is not None

    def run(self, instruction: str) -> dict:
        parsed = parse_instruction(instruction)
        required_object_sizes = tuple(
            int(constraint["arguments"]["size"])
            for constraint in parsed.constraints
            if constraint["kind"] == "size"
        )
        case_id = f"interactive_{uuid.uuid4().hex[:10]}"
        started = time.perf_counter()
        agent = self.agent()
        validate_inference_budget(parsed, agent)
        with self._run_lock:
            result = agent.run(
                case_id=case_id,
                instruction=parsed.instruction,
                constraints=list(parsed.constraints),
                required_object_sizes=required_object_sizes,
            )
        elapsed = time.perf_counter() - started
        initial_program = result.generation.program
        if initial_program is None:
            raise ValueError("generator did not produce a valid initial program")

        steps = []
        for step in result.steps:
            steps.append(
                {
                    "step": step.step,
                    "svg": render_svg(step.program),
                    "program": step.program.to_dict(),
                    "verification": verification_payload(step.verification),
                    "action": (
                        step.selected_action.to_dict()
                        if step.selected_action is not None
                        else None
                    ),
                    "predicted_gain": step.predicted_gain,
                    "candidate_count": step.candidate_count,
                    "accepted": step.accepted,
                    "stop_reason": step.stop_reason,
                }
            )

        return {
            "ok": True,
            "case_id": case_id,
            "original_instruction": instruction,
            "instruction": parsed.instruction,
            "constraints": list(parsed.constraints),
            "initial": {
                "svg": render_svg(initial_program),
                "program": initial_program.to_dict(),
                "verification": verification_payload(result.steps[0].verification),
                "audit": audit_payload(initial_program, parsed.constraints),
            },
            "steps": steps,
            "final": {
                "svg": render_svg(result.final_program),
                "program": result.final_program.to_dict(),
                "verification": verification_payload(result.final_verification),
                "audit": audit_payload(result.final_program, parsed.constraints),
            },
            "metrics": {
                "elapsed_seconds": elapsed,
                "verification_calls": result.verification_calls,
                "accepted_edits": sum(
                    step.accepted and step.selected_action is not None
                    for step in result.steps
                ),
            },
            "controller": {
                "max_edits": agent.config.max_edits,
                "stop_confidence": agent.config.stop_confidence,
                "min_predicted_gain": agent.config.min_predicted_gain,
                "final_stop_reason": result.steps[-1].stop_reason,
            },
            "decoding": {
                "prompt_locked_fields": ["size"],
                "required_object_sizes": list(required_object_sizes),
            },
        }


SERVICE: CanvasAgentService


class DemoHandler(BaseHTTPRequestHandler):
    server_version = "CanvasAgentDemo/1.0"

    def _send(
        self,
        body: bytes,
        *,
        status: int = 200,
        content_type: str = "application/json; charset=utf-8",
        cache: str = "no-store",
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, payload: dict, status: int = 200) -> None:
        self._send(
            json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            status=status,
        )

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        if path == "/api/health":
            self._json(
                {
                    "ok": True,
                    "models_loaded": SERVICE.loaded,
                    "device": SERVICE.device,
                    "supported": {
                        "objects": "1-4",
                        "canvas": "9x9",
                        "coordinates": "0-8",
                        "prompt_mode": "controlled scene description",
                    },
                }
            )
            return
        if path == "/api/examples":
            self._json({"ok": True, "examples": EXAMPLES})
            return
        if path in {"/", "/interactive"}:
            self._serve_file(ROOT / "interactive" / "index.html")
            return
        relative = path.lstrip("/")
        if not relative:
            relative = "index.html"
        if any(part.startswith(".") for part in Path(relative).parts):
            self._json({"ok": False, "error": "invalid path"}, 403)
            return
        target = (ROOT / relative).resolve()
        try:
            target.relative_to(ROOT)
        except ValueError:
            self._json({"ok": False, "error": "invalid path"}, 403)
            return
        self._serve_file(target)

    def _serve_file(self, path: Path) -> None:
        if not path.is_file():
            self._json({"ok": False, "error": "not found"}, 404)
            return
        content_type = mimetypes.guess_type(path.name)[0] or (
            "application/octet-stream"
        )
        if path.suffix == ".svg":
            content_type = "image/svg+xml"
        cache = (
            "no-store"
            if path.suffix.lower() in {".html", ".json"}
            else "public, max-age=60"
        )
        self._send(
            path.read_bytes(),
            content_type=content_type,
            cache=cache,
        )

    def do_POST(self) -> None:
        path = self.path.split("?", 1)[0]
        if path not in {"/api/run", "/api/parse"}:
            self._json({"ok": False, "error": "not found"}, 404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._json({"ok": False, "error": "invalid content length"}, 400)
            return
        if length <= 0 or length > 64_000:
            self._json(
                {"ok": False, "error": "request body is empty or too large"}, 400
            )
            return
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("JSON body must be an object")
            instruction = str(payload.get("instruction", "")).strip()
            if not instruction:
                raise ValueError("instruction must not be empty")
            if len(instruction) > 4_000:
                raise ValueError("instruction is too long")
            if path == "/api/parse":
                parsed = parse_instruction(instruction)
                self._json(
                    {
                        "ok": True,
                        "instruction": parsed.instruction,
                        "constraints": list(parsed.constraints),
                    }
                )
                return
            result = SERVICE.run(instruction)
            self._json(result)
        except InstructionParseError as exc:
            self._json(
                {
                    "ok": False,
                    "error": str(exc),
                    "hint": (
                        "Use the controlled format shown in the examples: "
                        "exactly N objects, explicit x/y/size, optional "
                        "object relations and connections."
                    ),
                },
                400,
            )
        except ValueError as exc:
            self._json({"ok": False, "error": str(exc)}, 400)
        except Exception:
            traceback.print_exc()
            self._json(
                {
                    "ok": False,
                    "error": "agent inference failed; see the terminal for details",
                },
                500,
            )

    def log_message(self, fmt: str, *args) -> None:
        sys.stderr.write(
            "%s - - [%s] %s\n"
            % (self.address_string(), self.log_date_time_string(), fmt % args)
        )


def main() -> None:
    global SERVICE
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    SERVICE = CanvasAgentService(args.device)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), DemoHandler)
    print(f"CanvasAgent interactive demo: http://127.0.0.1:{args.port}/")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

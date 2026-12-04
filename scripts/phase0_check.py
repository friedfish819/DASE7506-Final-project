"""End-to-end Phase 0 acceptance check.

This script validates the shared contracts, runs the unit test suite, applies a
sample edit, renders deterministic SVG artifacts, and writes a machine-readable
report.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from canvasagent.dsl.parser import parse_tokens  # noqa: E402
from canvasagent.dsl.tokenizer import tokenize_program  # noqa: E402
from canvasagent.edit import apply_edit  # noqa: E402
from canvasagent.render.svg import render_svg  # noqa: E402
from canvasagent.schema import (  # noqa: E402
    AgentState,
    EditAction,
    GeneratorOutput,
    Program,
    ReviserOutput,
    VerifierOutput,
)
from canvasagent.validation import (  # noqa: E402
    validate_generator_consistency,
    validate_verifier_references,
)


FIXTURES = ROOT / "fixtures"
ARTIFACTS = ROOT / "artifacts" / "phase0"
CONTRACT_FILES = (
    ROOT / "spec" / "decisions.md",
    ROOT / "spec" / "dsl.md",
    ROOT / "spec" / "interfaces.md",
    ROOT / "spec" / "data_protocol.md",
    ROOT / "configs" / "data_splits.json",
    ROOT / "fixtures" / "sample_program.json",
    ROOT / "fixtures" / "sample_generator_output.json",
    ROOT / "fixtures" / "invalid_generator_output.json",
    ROOT / "fixtures" / "sample_verifier_output.json",
    ROOT / "fixtures" / "sample_edit_action.json",
    ROOT / "fixtures" / "sample_reviser_output.json",
    ROOT / "fixtures" / "sample_agent_state.json",
    ROOT / "canvasagent" / "schema.py",
    ROOT / "canvasagent" / "validation.py",
    ROOT / "canvasagent" / "dsl" / "constants.py",
    ROOT / "canvasagent" / "dsl" / "tokenizer.py",
    ROOT / "canvasagent" / "dsl" / "parser.py",
    ROOT / "canvasagent" / "edit.py",
    ROOT / "canvasagent" / "render" / "svg.py",
)


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def run_unit_tests() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "unittest",
            "discover",
            "-s",
            "tests",
            "-v",
        ],
        cwd=ROOT,
        check=False,
        text=True,
        capture_output=True,
    )
    if result.returncode != 0:
        sys.stderr.write(result.stdout)
        sys.stderr.write(result.stderr)
        raise SystemExit("Phase 0 unit tests failed")
    test_stderr_lines = [line for line in result.stderr.splitlines() if line.strip()]
    if test_stderr_lines:
        print(test_stderr_lines[-1])


def main() -> None:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    run_unit_tests()

    program_raw = load_json(FIXTURES / "sample_program.json")
    program = Program.from_dict(program_raw)
    generator = GeneratorOutput.from_dict(
        load_json(FIXTURES / "sample_generator_output.json")
    )
    verifier = VerifierOutput.from_dict(
        load_json(FIXTURES / "sample_verifier_output.json")
    )
    action = EditAction.from_dict(load_json(FIXTURES / "sample_edit_action.json"))
    reviser = ReviserOutput.from_dict(
        load_json(FIXTURES / "sample_reviser_output.json")
    )
    agent_state = AgentState.from_dict(load_json(FIXTURES / "sample_agent_state.json"))
    invalid_generator = GeneratorOutput.from_dict(
        load_json(FIXTURES / "invalid_generator_output.json")
    )

    tokens = tokenize_program(program)
    parsed = parse_tokens(tokens)
    if not parsed.valid or parsed.program != program:
        raise SystemExit("AST to token to AST round-trip failed")
    if generator.ast != program or generator.tokens != tokens:
        raise SystemExit("Generator fixture does not match canonical program")
    validate_generator_consistency(generator)
    validate_verifier_references(verifier, program)
    invalid_parse = parse_tokens(invalid_generator.tokens)
    if invalid_parse.valid:
        raise SystemExit("Negative token fixture unexpectedly parsed")
    validate_generator_consistency(invalid_generator)

    contract_hashes = {
        str(path.relative_to(ROOT)).replace("\\", "/"): sha256(path)
        for path in CONTRACT_FILES
    }

    initial_svg = ARTIFACTS / "sample.svg"
    render_svg(program, initial_svg)
    edited = apply_edit(program, action)
    edited_svg = ARTIFACTS / "sample_edited.svg"
    render_svg(edited, edited_svg)

    report = {
        "status": "pass",
        "schema_version": program.schema_version,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "fixtures": {
            "program": "pass",
            "generator": "pass",
            "invalid_generator": "pass",
            "verifier": "pass",
            "edit_action": "pass",
            "reviser": "pass",
            "agent_state": "pass",
        },
        "round_trip": {
            "token_count": len(tokens),
            "object_count": len(program.objects),
            "connection_count": len(program.connections),
        },
        "verifier": {
            "global_score": verifier.global_score,
            "constraint_count": len(verifier.constraints),
            "calibrated": verifier.calibrated,
        },
        "agent": {
            "case_id": agent_state.case_id,
            "selected_action": reviser.selected_action_id,
            "edited_object_count": len(edited.objects),
        },
        "contract_sha256": contract_hashes,
        "artifacts": {
            "sample_svg": {
                "path": str(initial_svg.relative_to(ROOT)).replace("\\", "/"),
                "sha256": sha256(initial_svg),
            },
            "sample_edited_svg": {
                "path": str(edited_svg.relative_to(ROOT)).replace("\\", "/"),
                "sha256": sha256(edited_svg),
            },
        },
    }
    report_path = ARTIFACTS / "phase0_report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

# Phase 0 Acceptance Checklist

Phase 0 is complete when all items below pass from a clean Python environment.

## Shared contract

- [x] One canonical AST schema exists.
- [x] Token grammar and parser exist.
- [x] Generator output contract exists.
- [x] Verifier output contract exists.
- [x] Edit action and reviser output contracts exist.
- [x] Agent state contract exists.
- [x] Data split manifest and leakage rules exist.

## Executable evidence

- [x] Fixture JSON files are accepted by the schema.
- [x] AST to tokens to AST round-trip preserves the canonical program.
- [x] The renderer creates deterministic SVG output.
- [x] Every edit operation can be applied to a canonical AST.
- [x] Invalid structural cases are rejected.
- [x] All three members can use the same fixtures and shared package.

## Commands

```bash
python -m unittest discover -s tests -v
python scripts/phase0_check.py
```

Expected artifacts:

```text
artifacts/phase0/sample.svg
artifacts/phase0/sample_edited.svg
artifacts/phase0/phase0_report.json
```

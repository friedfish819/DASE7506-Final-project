# CanvasAgent Phase 0 Freeze Record

Contract version: `1.0.0`

Status: ready for three-member review

## Scope of this freeze

The following artifacts are shared and versioned:

- canonical AST and DSL token grammar;
- deterministic SVG renderer;
- generator output contract;
- verifier output contract;
- edit action and reviser output contracts;
- agent state contract;
- data split manifest and leakage guards;
- accepted fixtures and executable contract tests.

No member should copy these definitions into a private module or change field
names locally.

## Required review

Each member should run the commands below from the repository root and confirm
that they can use the same fixtures without modifying them.

```bash
python -m unittest discover -s tests -v
python scripts/phase0_check.py
```

Expected result:

```text
70 tests passed
artifacts/phase0/phase0_report.json has status = pass
```

## Sign-off

| Member | Responsibility | Contract reviewed | Tests run | Date |
|---|---|---|---|---|
| Member A | DSL, AST, tokenizer, generator | [ ] | [ ] | |
| Member B | renderer consumer, visual verifier | [ ] | [ ] | |
| Member C | edit actions, reviser, controller, visualization | [ ] | [ ] | |

## Intended work unblocked by this freeze

Member A can implement:

- instruction tokenizer;
- scene data generator;
- decoder-only program generator;
- grammar-constrained decoding.

Member B can implement:

- SVG raster preprocessing;
- positive/negative scene perturbation;
- text-image visual verifier;
- constraint checks and calibration.

Member C can implement:

- edit candidate enumeration;
- edit ranking model;
- controller state transitions;
- mock-based visualization before model checkpoints exist.

## Change policy

- A compatible clarification may add documentation without changing JSON fields.
- Any field, enum, token order, ID rule, or payload change requires a schema
  version increment.
- The version increment requires all-member review and rerunning the acceptance
  commands.
- Test inputs and targets remain separate and are never exposed to the agent.

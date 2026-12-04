# Visual Verifier Evidence

## Main results

- `validation_full.json`: 2,500 validation scenes, 5,000 positive/negative
  images, and 65,410 constraint checks.
- `id_test_full.json`: all 2,500 in-distribution test scenes.
- `compositional_full.json`: all 1,000 held-out shape-color scenes.
- `validation_500_position_aware.json`: earlier positional model baseline.

## Acceptance and visual evidence

- `member_b_report.json`: one-command acceptance status and checkpoint hash.
- `member_b_smoke.json`: 50-record smoke evaluation.
- `gallery/index.html`: images, 9x9 attention overlays, constraint
  probabilities, and ground-truth checks.

## Key finding

The verifier is strong in distribution: 97.50% per-constraint accuracy, 0.893
constraint AUC, and 78.48% sample-level all-satisfied accuracy on the full ID
test. Position is solved almost perfectly.

Compositional generalization to unseen shape-color pairs is poor: positive
retention drops to 13.4% on the compositional split. This is reported as a
limitation and an opportunity for the revision policy rather than hidden.

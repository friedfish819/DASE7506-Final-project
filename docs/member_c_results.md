# Member C Results

## Selected checkpoint

```text
checkpoints/reviser/best.pt
SHA-256 792c09194a288a1328824123c52ce77d77f676bdccaaf098a780cb13d05bad24
```

The revision policy is a 28,417-parameter candidate scorer. It consumes a
fixed verifier-state vector and structured edit features, and predicts the
expected improvement in satisfied constraints.

## Reviser training

The training data contains 1,235 failing scenes and 27,196 edit candidates:

- 435 actual generator failures;
- 800 target scenes with one or two controlled perturbations.

On the held-out group split, the best checkpoint reaches approximately 99.1%
top-1 accuracy for selecting a candidate with maximum true immediate gain.

## Controller

The agent runs:

```text
generate -> verify -> candidate edits -> learned ranking
         -> verifier-gated acceptance -> repeat up to 3 edits -> verify/submit
```

Stopping uses a strict verifier confidence of 0.99. A candidate must have a
predicted gain of at least 0.3 and must improve the verifier score. The target
program and ground-truth constraints are not available to the agent.

## Closed-loop results

### Validation, 2,500 scenes

| Metric | Initial | Final |
|---|---:|---:|
| Constraint accuracy | 96.61% | 98.40% |
| All constraints satisfied | 58.0% | **79.72%** |

- Absolute success gain: **+21.72 percentage points**.
- Incorrect → correct: **562**.
- Correct → incorrect: **19**.
- Average accepted edits: **0.251**.
- Average verification calls: **2.47**.

### ID test, 500 scenes

| Metric | Initial | Final |
|---|---:|---:|
| Constraint accuracy | 96.51% | 98.34% |
| All constraints satisfied | 56.8% | **78.8%** |

- Incorrect → correct: **114**.
- Correct → incorrect: **4**.

### Compositional test, 1,000 scenes

| Metric | Initial | Final |
|---|---:|---:|
| Constraint accuracy | 95.73% | 98.09% |
| All constraints satisfied | 44.2% | **71.9%** |

- Incorrect → correct: **278**.
- Correct → incorrect: **1**.

## Error analysis

The frozen generator's remaining in-distribution failures are dominated by
connection style. The verifier therefore most often exposes low-confidence
connection checks, and the learned reviser selects `SET_CONNECTION`. This is
visible in the accepted-action histogram: all accepted validation edits are
connection repairs.

The main remaining limitation is verifier recall: many generator failures are
still marked as satisfying all constraints, so the agent stops before trying a
repair. Conversely, five initially correct validation scenes are changed
incorrectly despite the verifier-installment gate.

## Visual evidence

- `artifacts/agent/gallery/index.html`: step-by-step generation and revision
  replays.
- `artifacts/agent/member_c_report.json`: one-command acceptance result.
- `artifacts/agent/validation_full.json`: main validation run.
- `artifacts/agent/id_test_500.json`: held-out in-distribution sample.
- `artifacts/agent/compositional_full.json`: full compositional evaluation.

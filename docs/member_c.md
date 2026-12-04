# Member C: Revision Policy and Closed-Loop Agent

## Scope

Member C owns the system that uses generator and verifier outputs to improve a
drawing program:

- constraint-targeted edit candidate generation;
- learned immediate-gain estimation for candidates;
- verifier-gated acceptance;
- bounded perceive-check-edit-submit controller;
- step-by-step replay visualization.

## Candidate generation

Candidates are generated from the constraints with the lowest verifier
probabilities. Each constraint contributes an expected correction first, then
structured decoy edits. Candidate pools are selected round-robin so one
constraint cannot consume the full candidate budget.

Supported edits include:

```text
MOVE RECOLOR SET_SHAPE RESIZE
ADD_OBJECT REMOVE_OBJECT
ADD_CONNECTION SET_CONNECTION REMOVE_CONNECTION
```

## Learned revision policy

The policy is a small MLP that receives:

- 38 verifier/context features;
- 51 structured candidate features;
- expected-value match indicators for the targeted constraint.

It predicts the immediate improvement in satisfied-constraint rate. Training
data contains actual generator failures plus one- and two-error perturbed
targets. The target program is never provided to the runtime agent.

## Controller

```text
generate
  -> verify
  -> rank candidate edits
  -> reject candidates below predicted-gain threshold
  -> verify candidate
  -> accept only if verifier score improves
  -> repeat up to three committed edits
  -> submit
```

Runtime defaults:

- verifier calibration threshold: 0.745;
- required stop confidence: 0.99;
- minimum predicted gain: 0.30;
- maximum committed edits: 3;
- maximum candidate checks per step: 2.

## Commands

```bash
python scripts/build_reviser_data.py --device cpu
python scripts/train_reviser.py --device cpu
python scripts/evaluate_agent.py --split validation
python scripts/visualize_agent.py --limit 12
python scripts/build_demo.py
python scripts/check_member_c.py --limit 100
```

## Outputs

```text
data/reviser/train_examples.npz
data/reviser/manifest.json
checkpoints/reviser/best.pt
checkpoints/reviser/training_summary.json
checkpoints/reviser/model_manifest.json
artifacts/agent/validation_500.json
artifacts/agent/id_test_500.json
artifacts/agent/compositional_200.json
artifacts/agent/gallery/index.html
artifacts/agent/member_c_report.json
```

## Integration API

```python
from canvasagent.agent import AgentConfig, CanvasAgent
```

The controller owns model loading and the closed-loop state. Members A and B
should not duplicate its decision logic in their notebooks.

## Limitations

- The generator's remaining in-distribution failures are mostly connection
  style, so accepted in-distribution edits are dominated by `SET_CONNECTION`.
- Verifier false negatives still leave 86 of 500 validation scenes unresolved.
- Verifier false positives caused 19 correct validation scenes to regress.
- Compositional results improve from 44.2% to 71.9%, driven mostly by
  connection repairs; remaining shape-color failures expose verifier limitations.

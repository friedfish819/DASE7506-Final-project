# Member B: Visual Verifier

## Scope

Member B owns the model that checks whether a rendered program satisfies the
instruction and the explicit scene constraints.

Inputs:

- rendered 72x72 RGB image produced by the deterministic Pillow rasterizer;
- instruction tokens;
- structured constraint features;
- the expected coarse object locations encoded by the constraints.

Outputs:

- one calibrated satisfaction probability per constraint;
- one overall score;
- one 9x9 attention map per constraint for visual inspection.

## Architecture

```text
RGB image -> small CNN -> 9x9 spatial feature map
instruction -> 2-layer text Transformer -> global text feature
constraint -> structured feature vector -> constraint embedding

constraint embedding + text
        + cross-attention over image
        + features at expected object cells
        + global image feature
        -> satisfaction logit and attention map
```

The model is approximately 378k parameters and is trained from random
initialization.

## Training data

Each source scene produces:

1. a positive image from the target AST;
2. a targeted negative image produced by a deterministic perturbation.

Negative types include object count, shape, color, size, position, spatial
relation, and connection errors. Labels are computed by the shared semantic
constraint checker, not guessed from the perturbation type.

## Commands

```bash
python scripts/train_verifier.py \
  --config configs/verifier_stage1.json \
  --device cpu

python scripts/train_verifier.py \
  --config configs/verifier_finetune.json \
  --resume checkpoints/repro/verifier_stage1/best.pt \
  --device cpu

python scripts/calibrate_verifier.py \
  --checkpoint checkpoints/repro/verifier_stage2/best.pt \
  --output checkpoints/repro/verifier_stage2/calibration.json

python scripts/evaluate_verifier.py \
  --checkpoint checkpoints/repro/verifier_stage2/best.pt \
  --calibration checkpoints/repro/verifier_stage2/calibration.json \
  --split validation
python scripts/visualize_verifier.py --split validation --limit 12
```

Outputs:

```text
checkpoints/verifier/best.pt
checkpoints/verifier/last.pt
checkpoints/verifier/vocabulary.json
checkpoints/verifier/calibration.json
checkpoints/verifier/training_summary.json
artifacts/verifier/*.json
artifacts/verifier/gallery/index.html
```

## Shared inference API

Members A and C should call:

```python
from canvasagent.verifier.inference import verify_program
```

The function accepts the current AST, instruction, constraints, calibration
temperature and threshold, and returns the shared `VerifierOutput` contract.

## Current scope limits

- The benchmark is a controlled 2D synthetic drawing environment.
- The visual verifier uses the instruction-derived expected positions as coarse
  attention cues.
- Compositional shape-color generalization remains harder than in-distribution
  validation and must be reported separately.

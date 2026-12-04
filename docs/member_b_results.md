# Member B Results

## Selected checkpoint

```text
checkpoints/verifier/best.pt
SHA-256 7dee1fa6b1f7ba19d8bc15fe590e592d96acc1493ec8f5950a19e720595e379f
```

The selected model is a 377,857-parameter text-image verifier initialized from
random weights. It uses a 2-layer text Transformer, a small CNN, a 9x9 spatial
feature map, cross-attention, and direct features at expected object locations.

## Calibration

| Item | Value |
|---|---:|
| Temperature | 0.65 |
| Constraint threshold | 0.745 |
| Validation BCE before calibration | 0.1204 |
| Validation BCE after calibration | 0.0996 |
| Sample balanced accuracy | 0.7828 |

## Validation, 2,500 records / 5,000 images

| Metric | Result |
|---|---:|
| Constraint accuracy | 97.50% |
| Constraint AUC | 0.8886 |
| Constraint F1 | 0.9870 |
| Constraint ECE | 0.0094 |
| Sample all-satisfied accuracy | 78.28% |
| Positive satisfied retention | 99.04% |
| Negative error detection | 57.52% |
| Sample global-score AUC | 0.7836 |

Constraint AUC by type:

| Constraint | AUC |
|---|---:|
| Object count | 0.9775 |
| Shape | 0.7363 |
| Color | 0.7328 |
| Size | 0.8080 |
| Position | 1.0000 |
| Spatial relation | 0.9093 |
| Connection | 0.7919 |

## ID test, 2,500 records / 5,000 images

| Metric | Result |
|---|---:|
| Constraint accuracy | 97.50% |
| Constraint AUC | 0.8928 |
| Sample all-satisfied accuracy | 78.48% |
| Positive satisfied retention | 98.92% |
| Negative error detection | 58.04% |
| Sample global-score AUC | 0.7870 |

This is the main in-distribution generalization result.

## Compositional test, 1,000 records / 2,000 images

| Metric | Result |
|---|---:|
| Constraint accuracy | 86.45% |
| Constraint AUC | 0.7075 |
| Sample all-satisfied accuracy | 44.3% |
| Positive satisfied retention | 13.4% |
| Negative error detection | 75.2% |
| Sample global-score AUC | 0.4458 |

Compositional generalization is a clear negative result. The model detects many
targeted errors but rejects too many valid images containing unseen shape-color
pairs. The paper should report this limitation rather than hide it.

## Visual evidence

- `artifacts/verifier/gallery/index.html`: rendered images, heatmaps,
  per-constraint probabilities, and ground-truth checks.
- `artifacts/verifier/member_b_report.json`: one-command acceptance result.
- `artifacts/verifier/validation_full.json`: full validation evaluation.
- `artifacts/verifier/id_test_full.json`: full in-distribution test evaluation.
- `artifacts/verifier/compositional_full.json`: compositional generalization.

# Member A Results

## Selected checkpoint

```text
checkpoints/generator/best.pt
SHA-256 c9d01123025eec45c3bc8432a9dec725c3ac0c6db08c1e0101994262750c87fd
```

The selected model is an 825,728-parameter decoder-only Transformer with a
61-token vocabulary and a 192-token maximum sequence length. It was initialized
randomly and trained only on generated CanvasAgent data.

## Training lineage

| Stage | Training data | Epochs | Validation loss | Purpose |
|---|---:|---:|---:|---|
| Stage 1 | 8,000 | 8 | 0.7055 | Learn the basic instruction-to-DSL mapping |
| Stage 2 | 24,000 | 4 | 0.2404 | Improve coordinate and connection coverage |
| Stage 3 | 24,000 | 2 | 0.2540* | Up-weight connection-related target tokens |

\*Stage 3 uses a connection-weighted loss, so its loss is not numerically
comparable with the earlier unweighted losses. Checkpoint selection also used
semantic constraint evaluation.

An additional two-epoch exploratory warm start was stopped after its first
epoch because the weighted validation loss increased to 0.2787 and the run was
not cost-effective on the available CPU. Its checkpoint was not selected.

## Main results

Validation set, 2,500 examples:

| Metric | Result |
|---|---:|
| Valid parse rate | 100.0% |
| Exact program rate | 57.96% |
| All constraints satisfied | 58.00% |
| Shape accuracy | 99.98% |
| Color accuracy | 99.98% |
| Size accuracy | 99.97% |
| Position accuracy | 99.98% |
| Spatial relation accuracy | 100.0% |
| Connection accuracy | 50.41% |

Compositional test, 1,000 examples:

| Metric | Result |
|---|---:|
| Valid parse rate | 100.0% |
| Exact program rate | 44.2% |
| All constraints satisfied | 44.2% |
| Connection accuracy | 47.18% |

ID test sample, 500 examples:

| Metric | Result |
|---|---:|
| Valid parse rate | 100.0% |
| Exact program rate | 56.8% |
| All constraints satisfied | 56.8% |
| Connection accuracy | 50.44% |

## Interpretation

The generator reliably reproduces object count, shape, color, size, coordinates,
and explicit spatial relations. Connection color, style, and direction remain
the dominant source of error. This provides a clear target for Members B and C:
the verifier should focus on connection attributes, and the reviser should
prioritize adding or replacing connections.

The 50-example acceptance check produced a 72% all-constraints rate, but this
small sample is not the main estimate. The full validation and compositional
evaluations above are the reported results.

## Evidence

- `artifacts/generator/validation_full.json`
- `artifacts/generator/compositional_full.json`
- `artifacts/generator/id_test_500.json`
- `artifacts/generator/member_a_report.json`
- `artifacts/generator/gallery/index.html`
- `checkpoints/generator/model_manifest.json`

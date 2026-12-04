# Member A: Data and Program Generator

## Scope

Member A owns the components that turn a controlled natural-language drawing
instruction into the shared program AST:

- instruction tokenizer and vocabulary;
- deterministic scene and instruction generation;
- semantic constraint checking;
- decoder-only Transformer;
- teacher-forced training;
- grammar-constrained decoding;
- generator checkpoint, evaluation, and visual sample gallery.

The renderer, verifier, and revision policy consume the outputs but are not
owned by Member A.

## Data

The authoritative split configuration is `configs/data_splits.json`.

```text
train             24,000
validation         2,500
ID test            2,500
compositional test 1,000
```

Each example includes:

```text
case_id, instruction, constraints, program, tokens, ood_tags
```

Test inputs and targets are stored in separate files. The generator only sees
the instruction.

Generate the data from scratch:

```bash
python scripts/generate_data.py
```

Outputs:

```text
data/generated/*.jsonl
data/generated/manifest.json
artifacts/generator/data_preview/preview/index.html
```

The generator checks cross-split instruction/program uniqueness and prevents
the four compositional shape-color pairs from entering train or validation.

## Model

The model is a decoder-only Transformer trained from random initialization.
It receives:

```text
<BOS> instruction tokens <SEP> program tokens <EOS>
```

The loss is computed only after `<SEP>`. The canonical model configuration is
`configs/generator.json`; the submitted checkpoint records the exact vocabulary
and model configuration.

At inference, a token-level state machine masks all invalid DSL continuations.
This guarantees that every emitted sequence can be parsed into the shared AST.

## Training

The selected checkpoint is already included. To reproduce the full three-stage
training lineage:

```bash
python scripts/train_generator.py \
  --config configs/generator_stage1.json \
  --device cpu

python scripts/train_generator.py \
  --config configs/generator_stage2.json \
  --resume checkpoints/repro/stage1/best.pt \
  --device cpu

python scripts/train_generator.py \
  --config configs/generator.json \
  --resume checkpoints/repro/stage2/best.pt \
  --output-dir checkpoints/repro/stage3 \
  --device cpu
```

For a short reproducibility test:

```bash
python scripts/train_generator.py \
  --config configs/generator_stage1.json \
  --device cpu \
  --max-train-samples 2000 \
  --max-validation-samples 400 \
  --epochs 1 \
  --max-steps-per-epoch 5
```

The default shipped configuration writes to `checkpoints/generator`. The
reproduction commands write to `checkpoints/repro/stage1`,
`checkpoints/repro/stage2`, and `checkpoints/repro/stage3`.

Checkpoint outputs for the submitted model:

```text
checkpoints/generator/best.pt
checkpoints/generator/last.pt
checkpoints/generator/vocabulary.json
checkpoints/generator/training_summary.json
```

The selected model is the Stage 3 checkpoint after connection-weighted
fine-tuning. Model lineage, hashes, and evaluation results are recorded in
`checkpoints/generator/model_manifest.json`.

## Evaluation

Evaluate a split:

```bash
python scripts/evaluate_generator.py --split validation --limit 500
```

Metrics include:

- valid parse rate;
- exact-program rate;
- all-constraints satisfaction;
- per-constraint accuracy by shape, color, size, position, spatial relation,
  and connection.

Generate a visual target/generated comparison:

```bash
python scripts/visualize_generator.py --split validation --limit 12
```

Output:

```text
artifacts/generator/gallery/index.html
```

## Interface handed to Members B and C

Member B and C should load the frozen generator with:

```python
from canvasagent.generation.constrained import (
    generate_program,
    load_generator_checkpoint,
)
```

They must not implement a second model-loading or DSL-decoding format.

## Known scope limits

- The instruction language is controlled and English-only.
- Object coordinates and sizes are stated explicitly.
- The generator targets the synthetic 9x9 benchmark, not open-domain drawing.
- The verifier and revision policy are separate downstream models.

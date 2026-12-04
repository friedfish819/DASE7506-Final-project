# CanvasAgent Data Protocol 0.1.0

The manifest in `configs/data_splits.json` is authoritative. This document
explains how the files will be generated and consumed.

## Split files

| Split | Inputs | Targets | Count |
|---|---|---|---:|
| Train | `data/generated/train.jsonl` | same record | 24,000 |
| Validation | `data/generated/validation.jsonl` | same record | 2,500 |
| ID test | `data/generated/id_test.inputs.jsonl` | `id_test.targets.jsonl` | 2,500 |
| Compositional test | `data/generated/compositional.inputs.jsonl` | `compositional.targets.jsonl` | 1,000 |

Training and validation records may contain targets because they are consumed
by training code. Test input and target files are separate.

## Input record

```json
{
  "case_id": "val_000001",
  "instruction": "Draw a red circle left of a blue square.",
  "constraints": [
    {
      "constraint_id": "left_of_obj_0_obj_1",
      "kind": "spatial_relation",
      "arguments": {
        "subject": "obj_0",
        "object": "obj_1",
        "relation": "left_of"
      }
    }
  ]
}
```

## Target record

```json
{
  "case_id": "val_000001",
  "program": {},
  "ood_tags": []
}
```

`program` follows the AST contract in `spec/dsl.md`.

## Generation rules

- Fixed top-level seed: `7506`.
- Each split has its own deterministic seed in `configs/data_splits.json`.
- Object counts follow the configured distribution.
- Shape and color pairing is sampled without replacement within a scene.
- A program contains at most four objects and six connections.
- Instructions are generated from scene constraints, not copied from targets at
  inference.
- Compositional test scenes contain at least three objects and one held-out
  shape-color pair.

## Leakage guards

- No normalized instruction appears across splits.
- No serialized AST appears across splits.
- Train, validation, and ID test exclude the compositional held-out
  shape-color pairs; only the compositional test contains them.
- Test inputs and targets have separate files.
- The inference process receives no target path and may not read the target
  directory.
- Model selection uses validation only.

## Manifest to produce later

After data generation, write `data/generated/manifest.json` with:

```text
dataset_version
generator_git_commit
generation_command
seed_policy
split_counts
sha256 per file
creation_time_utc
```

The manifest belongs in the public repository even when large generated data
files are regenerated from code.

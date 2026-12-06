# CanvasAgent

**Unified visual demo:** open `index.html` in a browser.

**Interactive model demo:** run `python scripts/run_demo_server.py` and open
`http://127.0.0.1:8000/`. The static public homepage remains independent of the
backend and is available at `/index.html`.

## Final report

- `DASE7506_3036801254_Wang Chaoyu.pdf`: IEEE A4 conference paper, at most 8 pages
  including references.
- `paper/manuscript_draft.md`: editable manuscript source.
- `paper/build_paper.py`: deterministic PDF builder.
- `paper/paper_check.json`: page-count, section, citation, and font checks.

Author names, Student IDs, and the public repository URL are read from
`paper/metadata.json`. Run `python paper/build_paper.py` to regenerate the
final submission PDF.

## Quick start

Tested with Python 3.12.4 on Windows. Python 3.11 or newer is required. No
external dataset download is needed: all data are generated deterministically
from the frozen configuration and random seeds.

```bash
python --version
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-lock.txt
python scripts/generate_data.py
python -m unittest discover -s tests -v
python paper/check_paper.py
```

The checked-in `checkpoints/*/best.pt` files are sufficient to reproduce all
reported evaluation and demo results without retraining. Their SHA-256 hashes
are printed by the canonical module acceptance scripts.

Phase 0 establishes the shared, executable contract for a three-person final
project. The final system trains three from-scratch models:

1. a text-to-DSL program generator;
2. a text-conditioned visual verifier;
3. a revision policy used by the closed-loop drawing agent.

Phase 0 froze the interfaces and verified that the three members could develop
their modules independently without format drift.

The program-generator implementation adds the deterministic dataset,
instruction tokenizer, decoder-only Transformer, training loop,
grammar-constrained decoder, generator evaluation, and visual gallery. See
`docs/member_a.md`.

The selected 0.83M-parameter generator reaches 100% valid parsing, 58.0%
all-constraint satisfaction on the full 2,500-example validation split, and
44.2% on the 1,000-example compositional split. Connection attributes remain
the main error source. See `docs/member_a_results.md`.

The selected 377,857-parameter visual verifier reaches 97.50% per-constraint
accuracy and 78.48% sample-level all-satisfied accuracy on the full ID test. It
does not generalize well to the held-out compositional shape-color pairs; see
`docs/member_b_results.md` for the full positive and negative results.

The closed-loop CanvasAgent combines all three models. On all 2,500 validation
scenes, it raises all-constraint success from 58.0% for one-shot generation to
79.72% after at most three verifier-gated revisions, with 0.25 average accepted
edits. A 500-scene development subset reached 81.8%.
On the full compositional split it raises success from 44.2% to 71.9%, with one
correct scene regressed. See `docs/member_c_results.md`.

## Shared design

```text
instruction -> generator -> tokens -> parser -> AST
                                                |
                                                v
                                             renderer
                                                |
                                                v
                                             verifier
                                                |
                                                v
                                         revision policy
                                                |
                                                +--> edit AST -> repeat
```

The JSON AST is the single canonical program representation. Raw model text is
never passed directly to the renderer.

## Quick check

From the project root:

```bash
python -m unittest discover -s tests -v
python scripts/phase0_check.py
```

The second command validates all fixtures, performs an AST/token round-trip,
applies one edit, renders initial and edited SVGs, and writes a machine-readable
report.

## Frozen artifacts

```text
spec/decisions.md          design decisions
spec/dsl.md                DSL and token grammar
spec/interfaces.md         JSON contracts
spec/data_protocol.md      split and leakage protocol
spec/phase0_acceptance.md  acceptance checklist
spec/phase0_signoff.md     three-member freeze and review record
configs/data_splits.json   authoritative data manifest
fixtures/                  accepted contract examples
canvasagent/schema.py      executable schema validators
canvasagent/dsl/           tokenizer and parser
canvasagent/render/svg.py  deterministic renderer
canvasagent/edit.py        executable edit semantics
tests/                     contract and negative tests
```

## Ownership

- Wang Chaoyu: DSL, AST, tokenizer, and program generator.
- Yu Ke: renderer consumption, visual verifier, and verifier output.
- Feng Qinfeng: edit actions, revision policy, agent controller, and visualization.

The schema, fixtures, and data manifest are shared review artifacts. No member
may introduce a private variant of these formats.

## Generator commands

```bash
python scripts/generate_data.py
python scripts/train_generator.py --config configs/generator_stage1.json --device cpu
python scripts/train_generator.py --config configs/generator_stage2.json --resume checkpoints/repro/stage1/best.pt --device cpu
python scripts/train_generator.py --config configs/generator.json --resume checkpoints/repro/stage2/best.pt --output-dir checkpoints/repro/stage3 --device cpu
python scripts/evaluate_generator.py --split validation --limit 500
python scripts/visualize_generator.py --split validation --limit 12
python scripts/check_member_a.py --limit 50
```

## Visual verifier commands

```bash
python scripts/train_verifier.py --config configs/verifier_stage1.json --device cpu
python scripts/train_verifier.py --config configs/verifier_finetune.json --resume checkpoints/repro/verifier_stage1/best.pt --device cpu
python scripts/calibrate_verifier.py --checkpoint checkpoints/repro/verifier_stage2/best.pt --output checkpoints/repro/verifier_stage2/calibration.json
python scripts/evaluate_verifier.py --split validation
python scripts/visualize_verifier.py --split validation --limit 12
python scripts/check_member_b.py --limit-records 50
```

## Closed-loop agent commands

```bash
python scripts/build_reviser_data.py --device cpu
python scripts/train_reviser.py --device cpu
python scripts/evaluate_agent.py --split validation --limit 500
python scripts/visualize_agent.py --limit 12
python scripts/build_demo.py
python scripts/check_member_c.py --limit 100
```

## Full paper-result reproduction

These commands use the checked-in checkpoints and reproduce the paper's main
metrics without retraining. On the recorded CPU they take several minutes.

```bash
# Generator: 2,500 validation; 500 ID-test sample; 1,000 compositional.
python scripts/evaluate_generator.py --split validation
python scripts/evaluate_generator.py --split id_test --limit 500
python scripts/evaluate_generator.py --split compositional

# Verifier: full 2,500 validation, 2,500 ID test, and 1,000 compositional.
python scripts/evaluate_verifier.py --split validation
python scripts/evaluate_verifier.py --split id_test
python scripts/evaluate_verifier.py --split compositional

# Agent: 2,500 validation; 500 ID-test sample; 1,000 compositional.
python scripts/evaluate_agent.py --split validation
python scripts/evaluate_agent.py --split id_test --limit 500
python scripts/evaluate_agent.py --split compositional

# Validate the final PDF and citations.
python paper/check_paper.py
```

Expected headline values are 58.00% generator all-constraint success,
97.50% verifier constraint accuracy with 0.8886 validation AUC, and 79.72%
closed-loop validation success.

## Interactive local demo

```bash
python scripts/run_demo_server.py --port 8000
```

The interactive page uses a controlled scene description; see
`docs/interactive_demo.md` for the accepted prompt grammar and API.

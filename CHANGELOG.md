# Changelog

## 0.5.0 - 2026-12-04

### Added

- final IEEE A4 conference paper, manuscript source, figures, and automated
  paper validation;
- English and Chinese abstracts, reproducibility statement, contribution
  statement, and AI-use disclosure;
- citation-order, page-count, exhibit-number, and embedded-font checks;
- repository packaging instructions and paper build dependencies.

## 0.4.0 - 2026-12-04

### Added

- `SET_SHAPE` and `SET_CONNECTION` edit operations;
- constraint-targeted candidate generation with decoy edits;
- learned candidate-gain revision policy;
- verifier-gated closed-loop controller;
- revision training data and checkpoint;
- validation, ID-test, and compositional closed-loop evaluations;
- step-by-step CanvasAgent replay gallery.
- unified browser demo at `index.html`.
- local interactive web demo with dynamic model inference and controlled prompt
  parsing.

## 0.3.0 - 2026-12-04

### Added

- deterministic 72x72 raster renderer;
- targeted positive/negative scene perturbations;
- text-image constraint verifier with local object features;
- temperature and threshold calibration;
- verifier evaluation, heatmaps, and visual gallery;
- final verifier checkpoint and model manifest;
- full validation, ID-test, and compositional evaluation artifacts.

## 0.2.0 - 2026-12-04

### Added

- deterministic 24,000/2,500/2,500/1,000 instruction-program dataset;
- instruction tokenizer with a 61-token vocabulary;
- 825,728-parameter decoder-only Transformer;
- teacher-forced training and connection-weighted fine-tuning;
- grammar-constrained decoding;
- generator evaluation and visual target/generated gallery;
- final Member A checkpoint, model manifest, and results report.

## 0.1.0 - 2026-12-04

### Added

- canonical 9x9 AST schema;
- normalized DSL tokenizer and strict parser;
- deterministic SVG renderer;
- generator output contract;
- verifier output contract with per-constraint checks;
- seven executable edit operations;
- reviser and agent-state contracts;
- accepted and negative fixtures;
- data split manifest, seeds, compositional holdout, and leakage guards;
- 71 contract, data, generator, verifier, reviser, prompt-parser, and decoding
  tests plus the
  acceptance scripts.

### Status

Phase 0 contract freeze candidate for three-member sign-off.

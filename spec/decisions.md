# CanvasAgent Phase 0 Decisions

Status: frozen contract draft for schema version `1.0.0`

## D01. One canonical program representation

The JSON AST is the source of truth. The model emits a token sequence, but the
parser must convert it to an AST before the renderer, verifier, reviser, or
visualizer consumes it.

```text
Generator -> tokens -> parser -> AST -> renderer -> SVG
```

No component may define its own private program format.

## D02. Fixed drawing scope

- Canvas: 9 by 9 white grid.
- Grid coordinate: integer `x` and `y` in `[0, 8]`; `(0, 0)` is top-left.
- Object count: 1 to 4.
- Shapes: circle, square, triangle, star.
- Object and connection colors: red, blue, green, yellow.
- Object size: integer 1 to 3.
- Connection styles: arrow, line.
- Maximum connections per program: 6.
- Maximum revision steps per agent episode: 3.

## D03. Canonical token order

Tokens are normalized to one object block per object, followed by all
connections, then `EOS`. `MOVE`, `RECOLOR`, and `RESIZE` are edit actions, not
tokens in the final normalized stream.

## D04. Stable ids

- Objects are represented in order as `obj_0`, `obj_1`, and so on.
- Connections are represented in order as `rel_0`, `rel_1`, and so on.
- Removing an object reindexes objects and connections. Incident connections
  are removed.
- A revised AST therefore remains directly tokenizable and renderable.

## D05. Structured feedback only

The verifier returns:

- one calibrated `global_score` in `[0, 1]`;
- an array of uniquely identified constraint checks;
- per-check satisfaction and confidence;
- optional object/relation references;
- optional structured evidence and heatmap reference.

No downstream component parses verifier prose.

## D06. One edit per agent step

The reviser returns ranked structured edit candidates and a stopping decision.
Exactly one candidate is selected for a non-stopping step. Edits are applied by
the shared `apply_edit` implementation, not reimplemented by each member.

## D07. No target leakage at inference

The agent may access the instruction, current AST, rendered image, verifier
output, and action history. It may not access the target AST, target SVG, target
image, oracle score, or gold constraints.

Test inputs and test targets are stored separately. Only the evaluator may join
them.

## D08. Data split ownership

`configs/data_splits.json` is the single source of truth for:

- dataset and schema versions;
- split counts and seeds;
- output paths;
- compositional holdout rules;
- leakage guards.

Any change to the manifest requires a version increment and all-member review.

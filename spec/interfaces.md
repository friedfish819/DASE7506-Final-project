# CanvasAgent JSON Interface Contract 1.0.0

All top-level messages include `schema_version` and use the exact keys shown
below. Unknown keys are rejected in Phase 0 so that model and UI outputs cannot
silently diverge.

## Generator output

```json
{
  "schema_version": "1.0.0",
  "request_id": "sample_case",
  "tokens": ["<BOS>", "ADD", "circle", "red", "2", "4", "1", "<EOS>"],
  "ast": {"schema_version": "1.0.0", "canvas": {}, "objects": [], "connections": []},
  "valid": true,
  "errors": [],
  "metadata": {"decode": "grammar_constrained"}
}
```

Rules:

- `valid = true` requires a complete AST and an empty `errors` array.
- `valid = false` requires `ast = null` and at least one explicit error.
- The token sequence and AST must describe the same normalized program.

## Verifier output

```json
{
  "schema_version": "1.0.0",
  "case_id": "sample_case",
  "global_score": 0.78,
  "constraints": [
    {
      "constraint_id": "blue_right_of_red",
      "kind": "spatial_relation",
      "satisfied": true,
      "confidence": 0.87,
      "object_ids": ["obj_0", "obj_1"],
      "relation_ids": [],
      "evidence": {"region": "right_half"}
    }
  ],
  "heatmap_ref": "artifacts/phase0/case_sample_heatmap.png",
  "calibrated": true
}
```

Allowed constraint kinds:

```text
object_count shape color size position spatial_relation connection
```

## Edit action

```json
{
  "schema_version": "1.0.0",
  "action_id": "edit_0001",
  "op": "MOVE",
  "payload": {"object_id": "obj_2", "x": 1, "y": 2},
  "reason_constraint_ids": ["green_triangle_left_of_red"]
}
```

Allowed operations and exact payload keys:

| Operation | Payload |
|---|---|
| `MOVE` | `object_id`, `x`, `y` |
| `RECOLOR` | `object_id`, `color` |
| `SET_SHAPE` | `object_id`, `shape` |
| `RESIZE` | `object_id`, `size` |
| `ADD_OBJECT` | `shape`, `color`, `x`, `y`, `size` |
| `REMOVE_OBJECT` | `object_id` |
| `ADD_CONNECTION` | `source_id`, `target_id`, `color`, `style` |
| `SET_CONNECTION` | `relation_id`, `color`, `style` |
| `REMOVE_CONNECTION` | `relation_id` |

## Reviser output

```json
{
  "schema_version": "1.0.0",
  "selected_action_id": "edit_0001",
  "should_stop": false,
  "candidates": [
    {"action": {}, "score": 0.82},
    {"action": {}, "score": 0.21}
  ],
  "stop_reason": null
}
```

Rules:

- A non-stopping decision selects exactly one candidate id.
- A stopping decision has `selected_action_id = null` and a non-empty
  `stop_reason`.
- Candidate ids are unique.

## Agent state

The agent state includes:

```text
schema_version case_id instruction step budget program verification
history status stop_reason
```

The controller, not an individual model, owns this object. The state contains no
target program or hidden evaluator fields.

## Fixtures

Accepted examples:

```text
fixtures/sample_program.json
fixtures/sample_generator_output.json
fixtures/sample_verifier_output.json
fixtures/sample_edit_action.json
fixtures/sample_reviser_output.json
fixtures/sample_agent_state.json
```

A negative generator example is provided in
`fixtures/invalid_generator_output.json`.

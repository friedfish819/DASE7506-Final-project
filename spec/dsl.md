# CanvasAgent Drawing DSL 1.0.0

## Canonical AST

```json
{
  "schema_version": "1.0.0",
  "canvas": {"width": 9, "height": 9, "background": "white"},
  "objects": [
    {
      "id": "obj_0",
      "shape": "circle",
      "color": "red",
      "x": 2,
      "y": 4,
      "size": 1
    }
  ],
  "connections": [
    {
      "id": "rel_0",
      "source_id": "obj_0",
      "target_id": "obj_1",
      "color": "yellow",
      "style": "arrow"
    }
  ]
}
```

The fixture in `fixtures/sample_program.json` is the accepted canonical example.

## Token grammar

```text
program  := BOS object+ relation* EOS
object   := ADD shape color x y size
relation := CONNECT source_index target_index color style
```

Example:

```text
<BOS>
ADD circle red 2 4 1
ADD square blue 7 4 1
CONNECT 0 1 yellow arrow
<EOS>
```

Requirements:

- All `ADD` operations precede all `CONNECT` operations.
- Object and connection indices are non-negative decimal integers.
- Shape, color, coordinate, size, and style tokens must belong to the allowed
  vocabulary.
- The parser returns either a complete AST or an explicit error.
- The renderer always receives an AST, never raw model text.

## Token vocabulary

Special tokens:

```text
<PAD> <BOS> <EOS> <UNK> <INVALID>
```

Operations:

```text
ADD CONNECT
```

Shapes:

```text
circle square triangle star
```

Colors:

```text
red blue green yellow
```

Connection styles:

```text
arrow line
```

Numerical tokens:

```text
0 1 2 3 4 5 6 7 8
```

Only the decimal digits required by the fixed canvas range are therefore valid
as standalone numeric tokens in schema `1.0.0`.

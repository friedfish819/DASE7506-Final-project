# Generator Evidence

## Main results

- `validation_full.json`: all 2,500 validation examples.
- `compositional_full.json`: all 1,000 compositional examples.
- `id_test_500.json`: first 500 ID-test examples.
- `validation_500_8k8ep.json`: earlier Stage 1 baseline.
- `validation_500_connection_weighted.json`: checkpoint comparison after
  connection-weighted fine-tuning.

## Acceptance and visual evidence

- `member_a_report.json`: one-command acceptance result and checkpoint hash.
- `member_a_check/`: one target/generated pair with all constraints passing.
- `gallery/index.html`: 12 target/generated cases with per-constraint checks.
- `data_preview/preview/index.html`: 12 generated dataset examples.
- `single_example.svg`: direct CLI generation example.

## Reading the results

The generator is strongest on object count, shape, color, size, coordinates, and
explicit spatial relations. Connection color/style/direction is the remaining
dominant error source. The full validation and compositional results are the
main estimates; the 50-example acceptance check is only a smoke test.

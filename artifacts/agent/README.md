# Closed-Loop Agent Evidence

## Main results

- `validation_full.json`: all 2,500 validation scenes.
- `id_test_500.json`: 500-scene held-out in-distribution evaluation.
- `compositional_full.json`: all 1,000 compositional scenes.
- `member_c_smoke.json`: one-command smoke evaluation.

## Main validation result

```text
Initial all-constraints success: 58.0%
Final all-constraints success:   79.72%
Absolute gain:                  +21.72 points
Average accepted edits:          0.2508
Average verification calls:      2.4664
Incorrect -> correct:            562
Correct -> incorrect:             19
```

The selected agent configuration accepts only candidates with predicted
immediate gain >= 0.3 and verifier-score improvement. All accepted validation
edits are connection repairs, reflecting the generator's dominant remaining
error mode.

## Visual evidence

- `gallery/index.html`: 12 step-by-step replay cases.
- `gallery/summary.json`: compact replay manifest.
- `member_c_report.json`: acceptance status and checkpoint hash.

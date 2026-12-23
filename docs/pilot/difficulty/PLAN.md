# Harder questions for the 1.5B checkpoint

The last mixed conversion answered 117 of 120 questions correctly. This follow-up compares the same pinned Qwen2.5-1.5B-Instruct FP16 source, Q4_0 and Q4_K_M conversions, CPU runtime and direct integer protocol as the [transfer study](../transfer/README.md). This is a design record, without independent preregistration.

## Calibration rule

Use 12 questions in each of ten bands. Additions have two operands of 5, 6, 7, 8 or 10 digits and require carrying. Products have operand lengths 2 × 1, 3 × 1, 4 × 1, 2 × 2 or 3 × 2. Exclude 0 and 1 as single-digit factors. In the 2 × 1 band, use first operands from 51 to 99.

For each operation, select the two bands closest to 65% accuracy across the two converted baselines. Rank by the sum of the absolute distances from 65% for the two baselines, breaking ties in the order above. Neither the source nor any restored model participates in selection. Keep both selected bands even if they miss the target.

Generate 30 new questions in each selected band with a separate deterministic stream. Exclude calibration and earlier suite questions, including reversed operands. Freeze their IDs and operands before running any intervention. Keep all 120 regardless of outcomes.

The [generator](../../../weightscan/difficulty.py) uses a separate stream for each split and band. The [tests](../../../tests/test_difficulty.py) pin the ordered questions by SHA-256. The challenge uses a6, a5, m22 and m41 in selection order. The [calibration records](calibration/) allow the selection to be checked independently.

## Comparisons

For both conversions, compare gates 0 and 11 together with gate 0 alone, the unchanged baseline and the mean of the three same-cost pairs (2 and 13, 7 and 18, 12 and 23). Report all singles, control scores, fixes and regressions. Verify tensor replacements and require identical fresh repeats of each baseline and pair. Use 20,000 paired question resamples within the four bands and the same draws across conversions. Count wins and losses separately.

As an exploratory sensitivity map, test the other 20 gates in the mixed conversion, alongside the eight singles from the pair study. Treat any new leading gate as a candidate for separate validation. Do not use its score as confirmatory evidence.

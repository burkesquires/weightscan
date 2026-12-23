# Do two restored gates help on harder questions?

**The answer depended on the conversion.** On the mixed Q4_K_M model, restoring the feed-forward gate matrices in blocks 0 and 11 fixed ten errors without losing a correct answer. The pair beat every matched control. On pure Q4_0 it fixed just one error and trailed two controls.

We tested the same Qwen2.5-1.5B-Instruct checkpoint and the same gate restorations as the [transfer study](../transfer/README.md). The questions changed. The earlier mixed baseline missed only three questions, which made a ten-answer gain impossible.

![Adding gate 11 to gate 0 gained four answers on Q4_K_M and lost two on Q4_0.](comparison.png)

## The cost of a second gate

Each score counts correct direct answers out of 120. The original FP16 checkpoint scored 89. One restored gate added 19,783,680 bytes and each pair added 39,567,360 bytes. All four pairs span 11 blocks.

| Conversion | Baseline | Gate 0 | Gate 11 | Both | 2 + 13 | 7 + 18 | 12 + 23 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Q4_0](pure/conversion.json) | 71 | 74 | 74 | [72](pure/pair-0-11-report.json) | [75](pure/pair-2-13-report.json) | [74](pure/pair-7-18-report.json) | [72](pure/pair-12-23-report.json) |
| [Q4_K_M](mixed/conversion.json) | 78 | 84 | 83 | [88](mixed/pair-0-11-report.json) | [83](mixed/pair-2-13-report.json) | [82](mixed/pair-7-18-report.json) | [80](mixed/pair-12-23-report.json) |

The mixed pair scored four higher than gate 0 alone and five higher than its best matched control. The pure pair scored two lower than gate 0 alone and three lower than its best matched control. The difference between the two conversions in the benefit of adding gate 11 was six answers, with a paired resampling range of +2 to +11.

### Which questions changed?

On the mixed model, seven fixes recovered an answer the FP16 source got right. Three solved a problem the source missed. Of 15 FP16 successes lost in conversion, eight remained wrong after the pair restoration. **Finishing one answer behind FP16 still left different mistakes.**

| Conversion and question | Correct | FP16 | Baseline | Gate 0 | Gate 11 | Both |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Q4_K_M · 681565 + 115727 | 797292 | 797292 | 692732 | 692732 | 692732 | **797292** |
| Q4_K_M · 47 × 31 | 1457 | 1467 | 1517 | 1457 | 1457 | **1457** |
| Q4_0 · 67 × 75 | 5025 | 4925 | 4925 | **5025** | 4925 | 4925 |

The first example was one of two additions that only the mixed pair fixed. The second shows both singles fixing the same problem. The third shows a fix lost when we added a second gate. The [summary](summary.json) lists every change in correctness under `target_changes`.

**Interaction** compares the joint gain with the sum of the two single gains. The mixed pair gained ten, while the singles gained six and five. That gives an interaction of −1, with a resampling range of −6 to +4. On pure Q4_0 the pair gained one, while each single gained three. Its interaction was −5, with a range of −10 to −1. Overlapping fixes and reversals both contribute to this measure.

## Which single gate helped most?

![Across all 28 gates in the mixed model, blocks 0, 2 and 14 tied for the largest net gain. The bars separate previous FP16 successes, other fixes and losses.](gates.png)

We restored one gate at a time in the mixed model. **Blocks 0, 2 and 14 tied at 84/120**, four behind the pair. Gates 0 and 14 each fixed six questions and lost none. Five of their fixes overlapped. Gate 2 fixed seven and lost one. Gate 20's unchanged total hid three fixes and three losses.

Of the 28 gates, 25 improved the score, two tied the baseline and one scored lower. This map covers every feed-forward gate in the 1.5B model, a subset of the 198 matrices that changed during conversion. We used the same questions to rank them, so any new candidate needs its own fresh test.

[Gate 0 and gate 11](mixed/pair-0-11-report.json) · [Gate 2](mixed/pair-2-13-report.json) · [Gate 14](mixed/gate-14-report.json) · [Gate 20](mixed/gate-20-report.json) · [All reports](mixed/)

## Where the gains came from

| Fresh group, 30 each | FP16 | Pure baseline | Pure pair | Mixed baseline | Mixed pair |
| --- | ---: | ---: | ---: | ---: | ---: |
| Six-digit sums with carrying | 26 | 17 | 18 | 20 | 23 |
| Five-digit sums with carrying | 21 | 19 | 19 | 20 | 22 |
| Two-digit × two-digit | 17 | 12 | 12 | 15 | 19 |
| Four-digit × one-digit | 25 | 23 | 23 | 23 | 24 |

We first ran each unmodified conversion on [120 calibration problems](calibration/). We chose two addition and two multiplication groups using a fixed rule that targeted 65% accuracy on both conversions. We then froze 30 separate problems per group. None repeated an earlier suite or calibration question, including reversed operands. Neither FP16 nor restored models contributed to the selection. See the [design and tie rule](PLAN.md).

## How much could the question mix matter?

| Change in correct answers | Q4_0 (95% range) | Q4_K_M (95% range) |
| --- | ---: | ---: |
| Pair minus baseline | +1 (0 to +3) | +10 (+5 to +16) |
| Pair minus gate 0 | −2 (−5 to 0) | +4 (+1 to +8) |
| Pair minus mean of three controls | −1.67 (−4 to +0.33) | +6.33 (+2.33 to +11) |

We resampled questions with replacement 20,000 times, preserving 30 per group and using identical draws across all models. The ranges describe sensitivity to the sampled questions. They exclude uncertainty from choosing bands, models, prompts and control pairs. They are descriptive and unadjusted for multiple comparisons.

Both baselines and all eight joint runs reproduced every answer in fresh processes. We compared checkpoint hashes with the earlier study, checked each restored weight matrix against FP16 and verified that other tensors matched the converted baseline. Each model returned only an integer with tools disabled. These measurements show sensitivity to a weight change, without identifying how the model computes an answer.

[Design](PLAN.md) · [Verify or reproduce](REPRODUCE.md) · [Full summary](summary.json) · [Scoring code](../../../tools/analyze_difficulty.py)

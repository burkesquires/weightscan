# Do the same two gates help across models?

**Only the 0.5B Q4_0 model improved on every matched control.** Restoring the feed-forward gate weights in blocks 0 and 11 gave that model seven more correct answers. The larger Q4_0 model gained one, and neither mixed-precision model gained any overall. These results give us a reason to test each conversion before spending extra storage on those gates.

![The target gained seven, zero, one and zero correct answers in the four conditions. The resampling ranges for the three new gains all include zero.](transfer.png)

## What changed

Every run used the same 120 arithmetic questions. Each row starts from one conversion of a Qwen2.5 Instruct checkpoint. We restored one or both gate matrices from that checkpoint's FP16 source. The links in the first column contain every answer, including mistakes.

| Model and conversion | FP16 | Baseline | Gate 0 | Gate 11 | Both | Fixed | Lost | Net |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [0.5B Q4_0](../replication/pair-0-11-report.json) | 102 | 34 | 37 | 37 | **41** | 8 | 1 | +7 |
| [0.5B Q4_K_M](small-mixed/pair-0-11-report.json) | 102 | 102 | 102 | 101 | **102** | 1 | 1 | 0 |
| [1.5B Q4_0](large-pure/pair-0-11-report.json) | 118 | 112 | 114 | 112 | **113** | 2 | 1 | +1 |
| [1.5B Q4_K_M](large-mixed/pair-0-11-report.json) | 118 | 117 | 118 | 115 | **117** | 1 | 1 | 0 |

A flat score can hide a useful fix and a new error. On 1.5B Q4_K_M the pair corrected `4129 + 1758` from 4207 to 5887. It also changed the correct answer to `5754 + 4237` from 9991 to 10000. On both larger models, gate 0 alone scored one higher than the pair at half the added storage cost.

### How much room was there to improve?

The larger mixed model missed only three questions. Even a perfect intervention could have gained at most three. The smaller mixed model missed 18, but its FP16 source was correct on only four of those. The corresponding counts for the original 0.5B Q4_0 model were 86 and 69.

After scoring, we looked up the eight questions the original pair had fixed. **Both mixed baselines already answered all eight correctly.** The larger Q4_0 baseline already got seven right, and its pair still missed the eighth, `17 × 4`. We selected these questions by their original outcomes, so this is a description of the overlap. It gives no independent estimate of future gains.

## Was this pair better than other pairs?

Within each row, all four pairs span 11 blocks, restore the same kind and shape of matrix and add the same number of bytes. The control scores link to their full reports. The last column subtracts the mean control score from the target score, in correct answers out of 120.

| Model and conversion | Target 0 + 11 | 2 + 13 | 7 + 18 | 12 + 23 | Lead over mean (95% range) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.5B Q4_0 | 41 | [38](../replication/pair-2-13-report.json) | [35](../replication/pair-7-18-report.json) | [30](../replication/pair-12-23-report.json) | +6.67 (1.67 to 12) |
| 0.5B Q4_K_M | 102 | [102](small-mixed/pair-2-13-report.json) | [101](small-mixed/pair-7-18-report.json) | [100](small-mixed/pair-12-23-report.json) | +1 (−3.33 to 5) |
| 1.5B Q4_0 | 113 | [110](large-pure/pair-2-13-report.json) | [112](large-pure/pair-7-18-report.json) | [114](large-pure/pair-12-23-report.json) | +1 (−2 to 4.33) |
| 1.5B Q4_K_M | 117 | [117](large-mixed/pair-2-13-report.json) | [116](large-mixed/pair-7-18-report.json) | [117](large-mixed/pair-12-23-report.json) | +0.33 (0 to 1) |

The target tied the best control on both mixed models and trailed blocks 12 and 23 on the larger Q4_0 model. On 0.5B, switching to mixed precision reduced the target's gain over baseline by seven answers (paired range −13 to −1). Its lead over the controls fell by 5.67 answers, but that paired range spans zero (−12.33 to 1). The evidence for a change in the target's advantage over other pairs is weaker.

**Interaction** measures how much the pair's gain exceeds the sum of its two single-gate gains. On the original model the two singles each gained three, so the interaction was 7 − 3 − 3 = +1. On 1.5B Q4_K_M the singles gained one and lost two. The interaction was also +1, even though the pair had zero net gain. All four interaction ranges include zero.

## What did the extra precision cost?

| Conversion details | Gate storage before restoration | Baseline bytes | Extra bytes per pair |
| --- | --- | ---: | ---: |
| [0.5B Q4_0](../replication/README.md) | Q4_0 | 360,662,880 | 12,529,664 |
| [0.5B Q4_K_M](small-mixed/conversion.json) | Q5_0 | 491,400,032 | 11,440,128 |
| [1.5B Q4_0](large-pure/conversion.json) | Q4_0 | 1,006,060,576 | 39,567,360 |
| [1.5B Q4_K_M](large-mixed/conversion.json) | Q4_K | 1,117,320,736 | 39,567,360 |

Q4_K_M is a conversion recipe. With this quantizer the smaller mixed model stored the tested gates in five-bit Q5_0 and the larger one used Q4_K. The recipe also changed other matrices. The smaller mixed baseline scored 68 higher than its pure baseline while using about 131 MB more. We cannot assign that difference to the gate encoding alone.

## How to read the evidence

- We reused the [matched-control questions](../replication/README.md) so every model faced exactly the same inputs. The original result was known. This comparison tests transfer across checkpoints and recipes on those inputs. It adds no fresh validation questions.
- Each of 20,000 resamples drew 30 questions with replacement from each group. We used the same sampled questions for all singles, pairs, models and recipes. The central 95% ranges describe how the differences vary with the sampled questions. They do not capture uncertainty about other tasks, model families or control selections.
- The controls were chosen deliberately. We kept the literal block numbers from the 24-block model when testing the 28-block model. Block 11 therefore sits at a different relative depth. Changing checkpoints also changes more than parameter count.
- Weightscan checked the restored tensor bytes against FP16 and the remaining tensors against the baseline. Each baseline and joint run reproduced all 120 answers in a fresh process. Repeats add no independent questions. The model gave direct integer answers with tools disabled. These scores cannot identify its internal arithmetic procedure.

**Next experiment.** Calibrate difficulty on separate examples, then freeze fresh problems that leave room for gains and losses on the larger models. Keep the same controls and report both regressions and fixes. Treat gate 0 alone as a comparison because it costs half as much as the pair.

[Design](PLAN.md) · [Reproduce or verify](REPRODUCE.md) · [Scores, ranges and paired differences](summary.json) · [Analysis code](../../../tools/analyze_transfer.py)

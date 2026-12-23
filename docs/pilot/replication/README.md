# Replicating the two-gate comparison

**Blocks 0 and 11 scored highest of the four pairs on this suite.** On 120 new questions, they raised the four-bit score from 34 to 41, three above the best matched control. The earlier large interaction weakened. Each gate alone now gained three answers, so combining them added just one more than the sum of those gains. Two control pairs exceeded that interaction.

The [transfer study](../transfer/README.md) repeats this comparison on the same questions with a larger checkpoint and a mixed-precision conversion.

![The target gained seven correct answers. Three equally sized controls gained four, gained one and lost four.](comparison.png)

## Results

The FP16 source got 102/120 correct. The same Q4_0 baseline scored 34/120 for all four comparisons. Each row links to the recorded answers, hashes and scores. The two single columns follow the block order in the first column.

| Blocks | First alone | Second alone | Both | Fixed | Lost | Net | Interaction | Pair-only gains |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [0 and 11](pair-0-11-report.json) | 37 | 37 | 41 | 8 | 1 | +7 | +1 | 3 |
| [2 and 13](pair-2-13-report.json) | 37 | 33 | 38 | 4 | 0 | +4 | +2 | 1 |
| [7 and 18](pair-7-18-report.json) | 34 | 33 | 35 | 3 | 2 | +1 | +2 | 0 |
| [12 and 23](pair-12-23-report.json) | 29 | 34 | 30 | 2 | 6 | −4 | +1 | 0 |

The target fixed eight problems that FP16 had answered correctly and lost one baseline success, 30 × 5. Three products required both restorations in this comparison. On 22 × 4, 15 × 4 and 17 × 4 the baseline and both single runs returned 8, 15 and 17. The pair returned 88, 60 and 68.

The [previous 120 questions](../interaction/README.md) produced eight net gains, an interaction of +6 and five pair-only gains, all additions. The new questions produced seven net gains, an interaction of +1 and three pair-only gains, all products. The accuracy improvement carried over. The size of the interaction and the kinds of questions that benefited varied. The target beat the best control by only three questions, and these results cover one model and conversion.

The baseline and all four pairs reproduced every answer in fresh processes. Weightscan verified each single and joint restoration against the source and baseline. The target and both of its singles matched the exact files from the earlier study.

## Experimental design

The [earlier experiment](../interaction/README.md) found that restoring the feed-forward gates in blocks 0 and 11 improved direct arithmetic accuracy. We kept the same pinned Qwen2.5-0.5B-Instruct FP16 source, Q4_0 conversion, recorder, four CPU threads, integer grammar, seed and prompt. This follow-up changes the questions and adds comparison pairs.

We chose blocks 2 and 13, 7 and 18, and 12 and 23 before running the new suite. They sample different depths without reusing any target or control block. Every pair spans 11 blocks and restores two matrices of the same type, adding 12,529,664 bytes. We had previously seen individual gate results on other questions. These controls were deliberately selected, so they cannot establish where the target ranks among all possible pairs.

We fixed 120 new questions before collecting answers. The four groups each have 30 problems. They cover two-digit sums without carrying, two-digit sums with carrying, four-digit sums with carrying and two-digit by one-digit products. No operand pair repeats an earlier question for that operation, including reversed operands. The suite is now public.

We compare correct answers against the same Q4_0 baseline. **Interaction** is the pair's gain minus the sum of the two individual gains. A pair-only gain is a question missed by the baseline and both singles, then answered correctly by the pair. These measures differ because individual results can overlap and a pair can also lose correct answers.

## Reproduce the comparison

The [pinned source and binary details](../README.md#reproduce-the-pilot) match the original experiment. From the checkout, use a new output directory and allow about 7 GB for local checkpoints. This optional recorder runs the supplied model with trusted local tools. It creates the baseline, eight singles, four pairs and fresh repeats of the baseline and each pair. Weightscan checks each pair against its singles, the baseline and FP16.

```sh
bin=/Applications/Ollama.app/Contents/Resources
python tools/replicate_gates.py fp16.gguf replication-runs \
  --quantizer "$bin/llama-quantize" --server "$bin/llama-server"
python tools/check_sensitivity_pilot.py --replication replication-runs
```

To recheck the published answers and scores without downloading any weights, run the first command below. The optional second command redraws the figure using Matplotlib.

```sh
python tools/check_sensitivity_pilot.py --replication docs/pilot/replication
python tools/plot_sensitivity.py docs/pilot/replication comparison.png
```

Rechecking recorded scores cannot establish which model ran. Use the original checkpoints to repeat the tensor checks. See the [interaction guide](../../ARITHMETIC.md#test-two-tensors-together) for the report fields.

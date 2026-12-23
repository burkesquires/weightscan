# How two restored gates changed arithmetic answers

**Restoring the feed-forward gates in blocks 0 and 11 together raised the four-bit model from 36 to 44 correct answers on 120 new problems.** The better single gate scored 38. Five questions were right only with both gates restored among the four experimental conditions. All five were additions.

The pair added 12.53 MB to the 360.66 MB Q4_0 file. The original FP16 model scored 99/120. Even after restoring both gates, the four-bit model missed most questions.

![Question-level comparison of the four runs. The pair alone fixed five additions and missed a product that gate 11 solved.](interaction.png)

## Three tests of the same pair

The [earlier study](../sensitivity/README.md) identified the two gates from a sweep of 44 individual matrices. We used the same Qwen2.5-0.5B-Instruct model, prompt, tool policy and CPU runtime. Each row below links to the complete answers and inspection evidence. The scores count correct answers.

| Questions | FP16 | Q4_0 | Gate 0 | Gate 11 | Both | Both vs best single | Interaction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Original 60 plus 30 easier controls](controls.json) | 46 | 12 | 15 | 15 | 15 | 0 | −3 |
| [Earlier 60-question follow-up](holdout.json) | 53 | 34 | 35 | 36 | 37 | +1 | 0 |
| [New 120-question validation](interaction.json) | 99 | 36 | 36 | 38 | 44 | +6 | +6 |

**Overlap on the first set.** Each gate and the pair fixed exactly the same three mistakes. Adding the individual gains would count each fix twice. The negative interaction here reflects that overlap. The pair retained all three gains.

**Separate gains on the second set.** Gate 0 fixed 4 × 8. Gate 11 fixed 7 + 3 and 5 × 5. The pair fixed all three without losing any baseline successes.

**Additional gains on the new set.** The individual score changes were zero and +2. Together the gates gained eight, six more than the sum of those changes. The interaction counts the difference between the combined change and the sum of individual changes. It can reflect gains, losses and overlap. It does not count questions exclusively solved by the pair.

## What happened on the 120 new problems?

We selected these questions after reviewing the earlier suites and fixed the operands before running any model on the new set. The questions focus on addition and multiplication. None repeats a previous question for the same operation, including reversed operand order.

| Problem type, 30 each | FP16 | Q4_0 | Gate 0 | Gate 11 | Both |
| --- | ---: | ---: | ---: | ---: | ---: |
| Two-digit addition without carrying | 26 | 8 | 7 | 9 | 13 |
| Two-digit addition with carrying | 29 | 18 | 18 | 17 | 18 |
| Four-digit addition with carrying | 20 | 4 | 4 | 4 | 6 |
| Two-digit by single-digit multiplication | 24 | 6 | 7 | 8 | 7 |

Compared with Q4_0, the pair changed 28 answers. Nine became correct, one became wrong, and 18 changed from one wrong answer to another.

- **Five gains needed both gates in this comparison.** These were 28 + 21, 23 + 14, 26 + 21, 26 + 53 and 7,725 + 7,356. On 26 + 53 the pair gave 79, even though FP16 gave 89. This is why the report separates gains from recoveries of FP16 successes.
- **Four gains carried over from the single trials.** The pair retained 14 + 12, 50 + 27, 4,710 + 5,462 and 45 × 3. Both single trials solved that last product.
- **One single-gate gain disappeared.** Gate 11 answered 46 × 4 correctly with 184. The pair gave 46, matching the baseline error.
- **One baseline success was lost.** Q4_0 answered 36 + 33 correctly with 69. All three restorations answered 79. The pair preserved two other baseline successes lost with gate 11 alone.

### What the experiment establishes

Each gate is a named matrix of learned weights. Weightscan verified that both matrices in the joint checkpoint matched the original FP16 storage and bytes. The other 289 tensors matched the Q4_0 baseline. Every single restoration matched the same baseline on 290 tensors. The GGUF metadata matched across the three variants and baseline. The source and each recorded checkpoint were bound to their SHA-256 digests.

Each of the three suites ran in seven fresh processes, covering the five checkpoints and repeats of Q4_0 and the pair. All supplied repeats matched every answer. The source, baseline and single runs also matched their earlier records on the first two suites. Repeats check stability and contribute no extra questions to the scores.

These are descriptive results for one conversion, one small model and one decoding protocol. The first two suites had already informed our choice of gates. The third was new to this experiment, with 90 additions and 30 products. It is now public. Differences in scores across suites can reflect different problems. Changing storage precision can change the runtime's computation as well as the stored values. The observations do not establish a particular internal reasoning mechanism or show that the same gains apply to other models.

## Recheck the evidence without model files

Run these commands from the checkout. The first reconstructs and checks the record digests, answer keys, score changes and interactions. Matplotlib is optional for redrawing the chart.

```sh
python tools/check_sensitivity_pilot.py
python tools/plot_sensitivity.py docs/pilot/interaction/interaction.json interaction.png
```

Use `python tools/check_sensitivity_pilot.py --export replay` to reconstruct record files under `replay/pairs/{controls,holdout,interaction}`. The repeat files reproduce the recorded bytes and cannot independently establish that inference happened.

## Reproduce the runs locally

Use the [pinned source and binaries](../README.md#reproduce-the-pilot) and a new working directory for generated files. The example runs from the checkout with `fp16.gguf` present. Allow about 3 GB for the model files. The conversion script builds the baseline, two single restorations and their pair. The recording script explicitly runs each trusted local GGUF on a private Unix socket. Weightscan itself works offline without running models.

```bash
set -e
bin=/Applications/Ollama.app/Contents/Resources
python tools/sweep_llama_math.py fp16.gguf models --quantizer "$bin/llama-quantize" \
  --blocks 0 11 --roles ffn_gate --pair
for suite in controls holdout interaction; do
  mkdir "$suite"
  for name in q4 blk.0.ffn_gate.weight blk.11.ffn_gate.weight pair repeat pair-repeat fp16; do
    model="models/$name.gguf"
    case "$name" in
      repeat) model=models/q4.gguf ;;
      pair-repeat) model=models/pair.gguf ;;
      fp16) model=fp16.gguf ;;
    esac
    python tools/record_llama_math.py "$model" --server "$bin/llama-server" \
      "--$suite" > "$suite/$name.json"
  done
  python -m weightscan map-sensitivity fp16.gguf models/q4.gguf \
    --source-run "$suite/fp16.json" --baseline-run "$suite/q4.json" \
    --repeat-run "$suite/repeat.json" \
    --variant models/blk.0.ffn_gate.weight.gguf "$suite/blk.0.ffn_gate.weight.json" \
    --variant models/blk.11.ffn_gate.weight.gguf "$suite/blk.11.ffn_gate.weight.json" \
    --pair models/pair.gguf "$suite/pair.json" \
    --pair-repeat-run "$suite/pair-repeat.json" --json > "$suite.json"
done
```

The [command guide](../../ARITHMETIC.md#test-two-tensors-together) defines the interaction fields. The fixed question sets live in [arithmetic.py](../../../weightscan/arithmetic.py). File identities, prompts, decoding settings and individual integer responses are in the three linked reports.

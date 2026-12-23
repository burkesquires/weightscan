# Arithmetic sensitivity to a single restored matrix

**The gates in blocks 0 and 11 each recovered three answers out of 34 lost to pure four-bit conversion.** On 60 fresh problems, block 0 recovered one answer and block 11 recovered two. Neither lost a baseline success on either set. Each adds 6.26 MB to the 360.66 MB Q4_0 file. These are small gains on one model and prompt.

We used the [same Qwen2.5-0.5B-Instruct FP16 source and runtime](../README.md#reproduce-the-pilot) as the earlier pilot. A tensor here is one named array of learned weights. Each trial restored **one entire matrix** to FP16 while the other 290 tensors matched the four-bit checkpoint. Weightscan checked each file and tensor digest, shape, storage type and metadata before associating it with the recorded answers.

![Net change from 12 correct answers. Block 0 and 11 feed-forward gates tie at plus three. Restoring the token embedding loses four.](map.png)

## What changed on the original questions

| Checkpoint | Original 60 | Easier 30 | Total 90 |
| --- | ---: | ---: | ---: |
| FP16 source | 20 | 26 | 46 |
| Q4_0 baseline | 3 | 9 | 12 |
| Q4_0 with block 0 gate restored | 4 | 11 | 15 |
| Q4_0 with block 11 gate restored | 4 | 11 | 15 |
| Q4_0 with block 22 value projection restored | 3 | 10 | 13 |
| Q4_0 with token embedding restored | 1 | 7 | 8 |
| Q4_0 with output projection restored | 3 | 9 | 12 |

Both leading gates fixed the same three mistakes. The answer to 4,876 + 3,229 changed from 7,106 to 8,105. The answer to 2 + 6 changed from 4 to 8, and 3 × 4 changed from 7 to 12. Each gate also changed 12 wrong answers into different wrong answers. Adding their individual gains together would double-count all three recoveries.

Across all 44 trials, 14 scores rose, 13 fell and 17 stayed flat. Four flat scores hid a gain and a loss. For example, restoring the block 0 key projection fixed 2 + 6 and broke 46 + 27. Only four distinct questions were ever recovered. The fourth was 7,778 + 6,666. No restoration changed which square roots were correct. The block 22 value projection had the largest relative weight error in the [earlier measurements](../tensors.json) but recovered only 2 + 6.

## Did the gains carry over?

The [two-gate study](../interaction/README.md) tests the combined restoration on both sets and on 120 additional questions.

We chose the two gates with the highest net score, then froze a separate set of 60 new problems in the three categories where we observed recoveries. No problem repeats an earlier operation and operand pair, even in reverse order. The new set differs in difficulty and contains no square roots. Compare models **within** each column.

| Checkpoint | Single-digit sums /20 | Single-digit products /20 | Four-digit sums with carrying /20 | Total /60 |
| --- | ---: | ---: | ---: | ---: |
| FP16 | 20 | 20 | 13 | 53 |
| Q4_0 | 18 | 7 | 9 | 34 |
| Block 0 gate restored | 18 | 8 | 9 | 35 |
| Block 11 gate restored | 19 | 8 | 9 | 36 |

Block 0 fixed 4 × 8. Block 11 fixed 7 + 3 and 5 × 5. Neither recovered a four-digit sum. FP16 got 20 questions right that Q4_0 missed, and Q4_0 got one right that FP16 missed. That leaves 20 opportunities for recovery despite a difference of 19 in their totals.

The follow-up suggests testing block 11 again on a larger independent set. A two-answer gain gives little evidence for a general advantage. These trials measure the effect of restoring storage precision under a particular runtime. They cannot identify a reasoning circuit, separate weight changes from different inference kernels, or estimate interactions between matrices. The [mixed-precision calibration](../calibration.md) remains a useful comparison for anyone choosing a practical conversion.

## Design and evidence

1. The first sweep covered all seven attention and feed-forward matrices in blocks 0, 11 and 22, plus the token embedding and output projection. Block 22 included the earlier high-error control.
2. After seeing the first 23 results, we added the 21 remaining feed-forward gates. This gives 44 distinct trials out of 170 changed matrices. The 126 untested matrices have no score.
3. Both sweeps used the original 60 questions followed by the [30 easier controls](../calibration.md). The two FP16 records agreed exactly. All four Q4_0 records, including the fresh repeats, agreed exactly. The baseline and source also reproduced the earlier answers for both sets.
4. The separate 60-question run used the same direct integer instruction, grammar, greedy decoding, four CPU threads, no tools and a fresh process per file. Its Q4_0 repeat agreed on every answer. Model execution is external to the scanner. A matching record digest alone cannot authenticate execution.

The [90-question map](map.json) and [60-question follow-up](holdout.json) include file and record digests, prompts, per-question answers, per-tensor measurements and score changes. Run the following from the checkout with NumPy installed. The first command independently recalculates the answers and score changes and verifies reconstructed record hashes. It requires no models. The second redraws the figure with optional Matplotlib.

```sh
python tools/check_sensitivity_pilot.py
python tools/plot_sensitivity.py docs/pilot/sensitivity/map.json map.png
```

### Rebuild the experiments

Use the [pinned source and binaries](../README.md#reproduce-the-pilot) with the working directory set to the checkout. The following Bash commands assume a trusted local `fp16.gguf` and the Ollama tools on macOS. Adjust the executable paths for your installation. Use fresh output directories and allow about 18 GB of space. The optional scripts explicitly run the model when supplied with a server.

```bash
bin=/Applications/Ollama.app/Contents/Resources
python tools/sweep_llama_math.py fp16.gguf runs \
  --quantizer "$bin/llama-quantize" --server "$bin/llama-server"
python tools/sweep_llama_math.py fp16.gguf gates --roles ffn_gate \
  --blocks 1 2 3 4 5 6 7 8 9 10 12 13 14 15 16 17 18 19 20 21 23 \
  --quantizer "$bin/llama-quantize" --server "$bin/llama-server"
cmp runs/q4.json gates/q4.json
cmp runs/fp16.json gates/fp16.json
cmp gates/q4.json gates/repeat.json
variants=()
for m in runs/*.weight.gguf gates/*.weight.gguf; do
  variants+=(--variant "$m" "${m%.gguf}.json")
done
python -m weightscan map-sensitivity fp16.gguf runs/q4.gguf \
  --source-run runs/fp16.json --baseline-run runs/q4.json --repeat-run runs/repeat.json \
  "${variants[@]}" --json > map.json
```

For the follow-up, reuse the original checkpoints. The final comparison also checks the repeat.

```bash
mkdir holdout
for n in q4 blk.0.ffn_gate.weight blk.11.ffn_gate.weight repeat fp16; do
  model="runs/$n.gguf"
  if [ "$n" = fp16 ]; then model=fp16.gguf; fi
  if [ "$n" = repeat ]; then model=runs/q4.gguf; fi
  python tools/record_llama_math.py "$model" --server "$bin/llama-server" \
    --holdout > "holdout/$n.json"
done
python -m weightscan map-sensitivity fp16.gguf runs/q4.gguf \
  --source-run holdout/fp16.json --baseline-run holdout/q4.json --repeat-run holdout/repeat.json \
  --variant runs/blk.0.ffn_gate.weight.gguf holdout/blk.0.ffn_gate.weight.json \
  --variant runs/blk.11.ffn_gate.weight.gguf holdout/blk.11.ffn_gate.weight.json --json > holdout.json
```

To recheck file isolation without inference, omit `--server` in both conversion commands and run `python tools/check_sensitivity_pilot.py --export replay`. Use the reconstructed records in `replay/map` and `replay/holdout` with the corresponding local checkpoints. The repeat files reconstructed from the reports have the same bytes as the baseline. They are copies for verification and add no independent evidence. Different conversions may produce different model hashes, in which case collect new records. See the [command reference](../../ARITHMETIC.md#map-single-tensor-sensitivity) for all validation rules.

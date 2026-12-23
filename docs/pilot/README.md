# Qwen2.5 arithmetic pilot

**Q8_0 kept all 20 baseline successes while reducing file size by 46.6%.** Q4_0 lost 17 of those successes and gained none. For this model and prompt, Q8_0 is the better space-saving choice if preserving arithmetic accuracy matters. Even the baseline got only one multiplication right.

All five checkpoints came from the same [Qwen2.5-0.5B-Instruct FP16 release](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67). A fresh process answered the same 60 fixed questions for each checkpoint. [See every answer side by side](answers.md).

**How to interpret 20/60.** FP16 scored 26/30 on easier controls. The pilot measures direct integer answers on a deliberately narrow mix of questions. The [follow-up evaluation](calibration.md) checks difficulty, wording, output constraints and a mixed-precision conversion.

| Checkpoint and record | File MB | Addition /20 | Multiplication /20 | Square roots /20 | Total /60 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [FP16](fp16.json) | 1266.4 | 15 | 1 | 4 | 20 |
| [Q8_0](q8.json) | 675.7 | 15 | 1 | 4 | 20 |
| [Q4_0](q4.json) | 360.7 | 3 | 0 | 0 | 3 |
| [Q4_0 with FP16 output](kept-output.json) | 556.4 | 3 | 0 | 0 | 3 |
| [Q4_0 with FP16 block 22 value projection](kept-v22.json) | 360.8 | 3 | 0 | 0 | 3 |

## What changed

The FP16 source has 170 F16 matrices and 121 F32 tensors. Each full conversion retyped all 170 matrices and preserved the remaining 121 tensors byte for byte. The [per-tensor measurements](tensors.json) include the number of changed values, maximum absolute error, root mean square error and relative L2. The eight-bit run changed 11 answers, all wrong on both runs. The four-bit run changed 55 answers. Its 17 regressions comprised 12 additions, one multiplication and four roots.

For example, FP16 and Q8_0 answered 36 + 59 correctly with 95. Q4_0 returned 185. All five missed 512 × 252 and √2209. The [input records](fp16.json) include exact question IDs, operands, final answers, model digests and the recorded protocol.

## Two one-tensor controls

The [sensitivity map](sensitivity/README.md) extends these controls to 44 matrices. It includes the 30 easier questions and checks the two leading gates on 60 fresh problems.

The [interaction study](interaction/README.md) restores both leading gates together and checks their combined effect on 120 additional questions.

The [matched-control replication](replication/README.md) compares the same two gates with three other pairs on 120 fresh questions. The [transfer study](transfer/README.md) reuses those questions across two model sizes and two conversion recipes.

The [calibrated challenge](difficulty/README.md) selects difficulty on separate examples, tests the larger model on 120 fresh problems and maps all 28 feed-forward gates in the mixed conversion.

I kept one matrix at FP16 in each of two additional conversions. Weightscan checked both controls against the full Q4_0 copy. In each pair, 290 tensors matched byte for byte, the reported metadata matched and only the named matrix changed storage.

| Matrix retained at FP16 | Why it was selected | Answers changed from Q4_0 | Recovered correct answers |
| --- | --- | ---: | ---: |
| `output.weight` | Final projection to token scores | 12 | 0 |
| `blk.22.attn_v.weight` | Largest relative L2 difference from FP16 among the 170 converted matrices, 14.70% | 7 | 0 |

The block 22 control was chosen after measuring the quantization errors. The result shows that the largest relative weight difference did not identify a one-matrix fix here. The two controls do not address interactions between matrices. A repeat of the full Q4_0 run in a fresh process produced the same 60 answers and an identical JSON record.

## Limits

This is one small model, one fixed public suite, and one direct-answer prompt. The decoder was constrained to digits and tools were disabled. It could not write intermediate steps. Each run used greedy decoding, seed 42 and a 20-token limit. The harness required an end-of-sequence stop and retained every question. These are measurements of exact answers under those settings. They cannot establish internal reasoning, behavior on other tasks, or the effect of other quantizers such as Q4_K_M. The low baseline leaves little room to detect additional losses on hard problems.

## Reproduce the pilot

Use the [pinned FP16 artifact](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/blob/9217f5db79a29953eb74d5343926648285ec7e67/qwen2.5-0.5b-instruct-fp16.gguf) as `fp16.gguf` in a working directory. Its SHA-256 is `8e0ae26000627ed62de0e78e41860af70094558b9d2913385c842a6aa06cf3fc`. The repository stores no model binaries. The pilot used Apple silicon, macOS, CPU inference with four threads, and the llama.cpp executables bundled with Ollama. The server reported build `b1-39febd2ad`. The quantizer SHA-256 was `5f21ae9cec6bc4e5c9cb8ebb56c283777e079d5ace64d21ff124ed4e2c0fadb3`.

Run the conversions from the same FP16 source, with `llama-quantize` on your path.

```sh
llama-quantize --pure fp16.gguf q8.gguf Q8_0 4
llama-quantize --pure fp16.gguf q4.gguf Q4_0 4
llama-quantize --pure --leave-output-tensor fp16.gguf kept-output.gguf Q4_0 4
llama-quantize --pure --tensor-type '^blk\.22\.attn_v\.weight$=f16' fp16.gguf kept-v22.gguf Q4_0 4
```

With the checkout as the working directory, the following command compares two local files against the included records. Each checkpoint must have exactly the digest in its record. Different conversion tools may produce different bytes.

```sh
weightscan compare-math fp16.gguf q8.gguf \
  --before-run docs/pilot/fp16.json --after-run docs/pilot/q8.json
```

To generate new records, use the optional [local recording harness](../../tools/record_llama_math.py). It runs each supplied GGUF through a trusted `llama-server` executable on a private Unix socket. This script uses the Qwen2.5 Instruct ChatML template and requires a build supporting the flags in the script. The Weightscan commands themselves perform no inference.

```sh
python tools/record_llama_math.py fp16.gguf --server /Applications/Ollama.app/Contents/Resources/llama-server > baseline.json
python tools/record_llama_math.py q4.gguf --server /Applications/Ollama.app/Contents/Resources/llama-server > candidate.json
weightscan compare-math fp16.gguf q4.gguf --before-run baseline.json --after-run candidate.json --json
```

The last command exits 1 when it reproduces the observed regressions. Keep the runtime and prompts identical across comparisons. See the [comparison guide](../ARITHMETIC.md#compare-two-checkpoints) for detailed interpretation.

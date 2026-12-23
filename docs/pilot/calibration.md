# What does 20 out of 60 mean?

The baseline struggled with multi-digit arithmetic under a direct-answer instruction. It also had too few correct products to measure much further deterioration. The test can reveal a large regression under these conditions. It gives a weak basis for comparing small changes or estimating general math ability.

## Difficulty

The original test has 20 questions per operation. Every multiplication involves at least two three-digit factors. The follow-up added 10 simpler questions per operation, using single-digit operands for addition and multiplication and square roots from 2 through 11. All questions count equally within each set. The sets were selected by hand and the easier questions were chosen after seeing the pilot.

| Operation | FP16 original | FP16 easier |
| --- | ---: | ---: |
| Addition | 15/20 | 10/10 |
| Multiplication | 1/20 | 7/10 |
| Square root | 4/20 | 9/10 |
| **Total** | **20/60** | **26/30** |

For multiplication, even a total loss of the original baseline's ability to answer the tested items could cost only one more point. This is a floor effect. Keep the easy and difficult sets separate. A future benchmark should include intermediate difficulty, especially two-digit products, and a larger held-out set of new problems.

## Prompt and conversion controls

| Test | FP16 | Pure Q4_0 | Mixed Q4_K_M recipe |
| --- | ---: | ---: | ---: |
| Original question, digits constrained | 20/60 | 3/60 | 19/60 |
| Same instruction, grammar removed | 20/60 | 3/60 | 19/60 |
| Equation ending in an equals sign, digits constrained | 22/60 | 4/60 | 21/60 |
| Easier questions, digits constrained | 26/30 | 9/30 | 30/30 |

I checked the answer key with integer arithmetic, including squaring the roots, and checked the prompt against the [Qwen chat template](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/tokenizer_config.json). The original FP16 and Q4_0 answers reproduced exactly in fresh runs. The three conditions on the original questions reuse the same items. They do not represent 180 independent questions.

I retained the 20-token limit and direct-answer instruction in every condition. Removing the grammar lets other characters through. A strict pass requires a complete response containing only 1–18 digits after trimming whitespace, with the correct integer value. In the unconstrained condition 7 FP16, 12 pure Q4_0 and 6 mixed responses failed the format or stop requirement. All stayed in the denominator. One pure Q4_0 response gave a correct equation, `13 + 24 = 37`, which failed the strict format. Allowing that response would raise that score to 4/60. None of these tests measured performance with written work or calculator access.

The Q4_K_M recipe used a larger 491.4 MB file, compared with 360.7 MB for pure Q4_0. The quantizer reported 145 fallbacks. Weightscan found 133 Q5_0, 13 Q8_0, 12 Q6_K, 12 Q4_K and 121 F32 tensors. Its 19/60 includes two regressions and one improvement relative to FP16. The result limits the original claim to the particular Q4_0 conversion. The mixed file's perfect easy score does not establish that quantization improved the model.

## Recheck the observations

The [630 recorded responses](calibration.json) include prompts, settings, model hashes, stop conditions and expected answers. Array positions correspond to FP16, pure Q4_0 and the mixed recipe in that order. The [pilot](README.md) describes the runtime and pinned source. The additional conversion command was `llama-quantize fp16.gguf q4km.gguf Q4_K_M 4`.

Each checkpoint used the same local server build with a fresh process, no tools, no prompt caching and greedy decoding. The rows are in execution order. Use the pilot's expression renderer and base prompt for `easy` and `direct`. For `no_grammar`, remove the grammar option only. For `equation`, replace `What is {question}?` with `{question} =` and keep the grammar.

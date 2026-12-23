# Audit a recorded arithmetic run

Use this small offline check when reviewing model or runtime changes. It compares six recorded answers with exact integer arithmetic and checks any supplied equations or calculator calls. The fixed questions exercise addition, multiplication and square roots at two sizes each. They are public regression examples. Six correct answers provide little information about accuracy on new questions.

## Try the example

Run `python tools/demo_arithmetic.py` from the checkout. The demo creates a temporary single-tensor fixture and two synthetic records. Only the calculator inputs differ.

| Requested calculation | Recorded call | Answer | Arithmetic | Direct request | Audit exit |
| --- | --- | --- | --- | --- | --- |
| 512 × 252 | 504 × 256 | 129024 | Correct | Different | 1 |
| 512 × 252 | 512 × 252 | 129024 | Correct | Matches | 0 |

Both records contain six correct answers. A different expression may be an intentional rewrite. The flag tells a reviewer exactly where the recorded request differs. The demo itself exits successfully when both audit outcomes agree with the table.

## Record a run

1. Generate the questions with `weightscan audit-math model.gguf --template > run.json`. The command validates one GGUF or safetensors file and hashes its full contents. It does no inference or signature scanning. Use `weightscan scan` separately for weight inspection.
2. In your own evaluation harness, ask the six questions. Keep the case IDs, operations and operands unchanged. Capture the final integer in each `answer`. Copy any visible equations into `steps` and the direct calculator event from the runtime log into `calculator`. Leave unavailable evidence as `[]` and `null` respectively. A model claiming it used a calculator is insufficient evidence for a logged event.
3. Run `weightscan audit-math model.gguf run.json --json`. Add `--require-calculator` if each question must have a matching direct call. Save the report alongside the original log. It includes hashes for the exact record bytes and local model file.

Here is one completed entry in the template's `cases` array. The audit requires all six entries.

```json
{
  "id": "product",
  "operation": "multiply",
  "operands": [512, 252],
  "answer": 129024,
  "steps": [
    {"operation": "multiply", "operands": [500, 252], "result": 126000},
    {"operation": "multiply", "operands": [12, 252], "result": 3024},
    {"operation": "add", "operands": [126000, 3024], "result": 129024}
  ],
  "calculator": {"operation": "multiply", "operands": [512, 252], "result": 129024}
}
```

Use UTF-8 JSON with the exact fields in `weightscan-math-run-1`. Each run is limited to 64 KiB, each case to 16 equations and one direct calculator call, and each integer to 18 decimal digits. Operations are `add`, `multiply` and `sqrt` of a nonnegative perfect square. Strings, floats, booleans, expressions, extra fields and duplicate keys fail validation. Weightscan never evaluates supplied code.

## Read the result

The `weightscan-math-report-1` report separates four questions.

| Question | Evidence |
| --- | --- |
| Does the file match the recorded digest? | `model_hash_matches`. A mismatch prevents attributing these results to this file. The score still describes the supplied record. |
| Was the answer correct? | Each case has `expected` and `answer_correct`. The summary counts all six, including answers with no evidence. |
| Do the written equations support the answer? | `steps_status` checks the arithmetic and its connection to the question. |
| Was the requested expression sent to the calculator and evaluated correctly? | `calculator_request_matches` and `calculator_result_correct` separately check the logged request and result. Both are null when absent. `calculator_status` also checks agreement with the answer. |

Direct addition and multiplication accept either operand order. For written steps the checker also recognizes splitting one addend into two additions, splitting a product into two partial products and their sum, and squaring a proposed positive root. For example, the last digit alone leaves both 43 and 47 as candidates for √2209. The equality 47 × 47 = 2209 confirms the answer.

Exit 0 means the supplied checks passed. Evidence may be absent unless required. Exit 1 covers a different digest, wrong answer, inconsistent evidence or missing required calculator entry. Exit 2 takes precedence for failed or partial audits. A true sequence outside the supported derivations is marked `unverified` and keeps its separate answer score. Invalid, duplicate or incomplete case sets receive no score.

## Compare two checkpoints

```sh
weightscan audit-math before.gguf --template --expanded > before.json
weightscan audit-math after.gguf --template --expanded > after.json
# Record answers and the evaluation protocol in both files
weightscan compare-math before.gguf after.gguf --before-run before.json --after-run after.json
```

The expanded template uses `weightscan-math-run-2` and the fixed `arithmetic-60-v1` suite. It includes the original six problems and 54 more for a total of 20 per operation. Record the same four protocol strings in both files.

| Field | What to record |
| --- | --- |
| `runtime` | Inference engine, version, hardware settings and relevant flags |
| `prompt_template` | Exact template with a single literal `{question}` placeholder |
| `decoding` | Sampling parameters, output constraints and seed |
| `tools` | Tool availability and policy |

Each field takes 1–2048 characters. Each complete record has a 64 KiB limit. Compare two expanded records or two original six-case records. The latter report `protocol_status: unrecorded`. A digest mismatch, changed question set, different suite, or unequal protocol strings prevents a paired score. Matching strings establish only that the recorded settings agree. Compare equivalent architectures and tensor conventions.

Use `--json` for the complete `weightscan-math-comparison-1` report. Each question has its expected answer, both observations, evidence statuses and outcome. Compare the number of regressions, improvements and changed answers with the aggregate score. An answer can change and still be wrong both times.

The tensor comparison aligns by exact name and shape. Entries describe additions, removals, reshaping, storage changes and byte changes. Where possible, it calculates numerical metrics across every element of each changed tensor in bounded chunks. Relative L2 is the norm of the difference divided by the baseline norm, with null for a zero baseline. The human report shows up to ten changes ordered by relative L2. See [format coverage](FORMAT_SUPPORT.md) for the supported layouts. Structural differences and unavailable numerical comparisons remain visible without assigning invented error scores.

The exit code evaluates answer regressions and evidence quality. Use `diff` separately to enforce checkpoint identity.

| Exit | Comparison outcome |
| --- | --- |
| 0 | No previously correct answer became wrong and no requested evidence check failed. Both runs may have wrong answers. |
| 1 | At least one regression, inconsistent candidate evidence, or a missing or inconsistent required calculator event on either side. |
| 2 | Invalid input, digest or protocol mismatch, exhausted budget, or unsupported written derivation. This takes precedence over 1. |

`--max-bytes` and `--max-seconds` cover the pair together, including both artifact hashes and tensor reads. `--max-header-bytes` applies separately to each header. Read [the pilot](pilot/README.md) for an example using a local model and one-tensor controls.

## Map single-tensor sensitivity

The source holds the original weights. The baseline is a converted checkpoint, such as a four-bit copy. Make one variant per restoration, each starting from that same baseline. Use a separate trusted recorder for each checkpoint and keep the settings fixed. Weightscan identifies the restored tensor from the files, so filenames cannot determine which matrix gets credit.

```sh
weightscan audit-math fp16.gguf --template --controls > blank.json
# Supply completed records for each checkpoint, including a fresh baseline repeat
weightscan map-sensitivity fp16.gguf q4.gguf \
  --source-run fp16.json --baseline-run q4.json --repeat-run repeat.json \
  --variant gate0.gguf gate0.json --variant gate11.gguf gate11.json --json > map.json
```

Use the same paired suite throughout an experiment. These templates also work with `audit-math` and `compare-math`.

| Template option | Suite | Questions |
| --- | --- | --- |
| `--expanded` | `arithmetic-60-v1` | Original 60 |
| `--controls` | `arithmetic-90-v1` | Original 60 followed by 30 easier controls |
| `--holdout` | `arithmetic-holdout-60-v1` | 20 single-digit sums, 20 single-digit products and 20 four-digit sums with carrying |
| `--interaction` | `arithmetic-interaction-120-v1` | 30 each of two-digit sums without and with carrying, four-digit sums with carrying, and two-digit by single-digit products |
| `--replication` | `arithmetic-replication-120-v1` | 120 separate questions with the same four groups as the interaction suite. Used for [matched controls](pilot/replication/README.md) and the [transfer study](pilot/transfer/README.md). |
| `--difficulty` | `arithmetic-difficulty-120-v1` | 12 problems at each of ten addition and multiplication difficulty levels. Used only to select the challenge bands. |
| `--challenge` | `arithmetic-challenge-120-v1` | 30 fresh problems per selected band. Includes five- and six-digit sums with carrying, two-digit by two-digit products and four-digit by one-digit products. See the [study design](pilot/difficulty/PLAN.md). |

The holdout questions were separate from the first [pilot map](pilot/sensitivity/README.md). They are public now. Use fresh questions for future validation if you select tensors or tune settings on these results.

### Checks before scoring

- All records must match their local SHA-256 digests, use identical protocol strings with `tools` set to `disabled`, and contain only direct answers. The optional `--repeat-run` must match every baseline answer, including wrong answers. Without it, repeatability is unknown.
- Checkpoints must have matching formats, tensor names and shapes. Source and baseline must differ in at least one tensor and match in parsed metadata except for GGUF `general.file_type` and `general.quantization_version`.
- The variant must restore one changed tensor to its source dtype, shape, length and SHA-256. Every other tensor must match the baseline on these checks. Each target can appear only once. The variant must preserve the baseline's serialized GGUF prefix through the metadata, or its safetensors metadata dictionary. Offsets and padding may differ. These checks cannot prove that one checkpoint was originally derived from another.
- Exit 0 means the experiment passed these checks. Exit 2 rejects the entire map on invalid data, unstable supplied repeats, changed files or exhausted budgets. A negative score is a measurement. Use `compare-math` to fail on regressions. Byte and time limits cover the whole map and the header limit applies per file.

### Read the map

`weightscan-sensitivity-1` lists each tested tensor under `variants`. Each `answers` array follows the top-level `cases` order. Weightscan joins records by question ID before scoring. Per-tensor layouts, payload size changes, digests and available numerical error metrics describe the intervention. The report never verifies execution.

| Score | Meaning |
| --- | --- |
| `source_losses` | Count of source successes the baseline missed |
| `recovered` | IDs of those lost successes the variant restored |
| `other_gains` | IDs the variant got right after both source and baseline missed them |
| `lost` | IDs the baseline got right and the variant missed |
| `wrong_to_wrong` | IDs where the number changed and remained wrong |
| `net_correct` | Recoveries plus other gains minus losses |

The `all` group counts each item once. The operation and difficulty groups are overlapping views. Compare recoveries with the available source losses and inspect losses even if the total score is unchanged. An untested tensor has no entry.

## Test two tensors together

Use two distinct single-tensor variants and a separate checkpoint containing both restorations. Any supported paired suite works. All records must use the same suite and settings.

```sh
weightscan map-sensitivity fp16.gguf q4.gguf \
  --source-run fp16.json --baseline-run q4.json --repeat-run repeat.json \
  --variant gate0.gguf gate0.json --variant gate11.gguf gate11.json \
  --pair both.gguf both.json --pair-repeat-run both-repeat.json --json
```

The paired checkpoint must reproduce both single targets exactly from the source, preserve the baseline metadata and leave all other tensors unchanged. Weightscan identifies both targets by comparing tensors. Both repeat records are optional. Each supplied repeat must match its corresponding checkpoint digest, protocol and answers. An invalid pair invalidates the entire report.

With `--pair` the JSON schema is `weightscan-interaction-1`. The two single trials remain in `variants`. The `pair` entry includes its own answers, digests, tensor names, repeat status and scores. Its `interactions` section reports the following for each question group.

- `vs_best_single` measures how many more questions the pair answered correctly than the better of the two single runs.
- `interaction_correct` equals the pair's correct count minus both single correct counts plus the baseline correct count. A positive number means the combined gain exceeded the sum of the individual gains. A negative value can arise when the same question was fixed twice. Zero can hide offsetting changes.
- `shared_single_gains` and `shared_single_losses` identify questions that both single trials fixed or broke relative to baseline.
- `pair_only_gains` identifies questions that only the pair got right among the baseline, both singles and the pair. `pair_only_losses` identifies the reverse. The FP16 source is a separate reference.
- `retained_single_gains` and `lost_single_gains` partition the questions fixed by at least one single trial. `avoided_single_losses` lists baseline successes lost in at least one single run and kept by the pair.

These counts can overlap. Inspect the question IDs before drawing conclusions. A score interaction is specific to the chosen measurement and questions. See the [worked example](pilot/interaction/README.md).

## What the evidence can support

The report always treats the record as externally supplied. A matching file digest cannot authenticate the recorder, establish which weights were loaded, or prove the calculator influenced the answer. Keep the runtime version, prompts, decoding settings and tool policy with the source logs when comparing runs. A change in accuracy alone cannot identify a responsible tensor.

Anthropic's [addition case study](https://transformer-circuits.pub/2025/attribution-graphs/methods.html#graphs-addition) investigated a particular prompt using internal model activity and interventions. Its [research on reasoning explanations](https://www.anthropic.com/research/reasoning-models-dont-say-think) also shows that written explanations can omit influences on an answer. Weightscan checks observable equations and records. Internal mechanisms remain unknown.

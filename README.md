[![Weightscan](docs/learn/weightscan.jpg)](https://burkesquires.github.io/weightscan/)

Weightscan checks **safetensors and GGUF** files offline. Use it to verify a download against a trusted copy, find which tensors changed between checkpoints, or check how those changes affected recorded arithmetic answers.

**[Start the interactive guide](https://burkesquires.github.io/weightscan/)** · [Download the illustrated PDF](https://burkesquires.github.io/weightscan/weightscan.pdf) · [Try the gate experiment](https://burkesquires.github.io/weightscan/#gates)

New to model weights? Check a calculator record, switch between recorded model runs and explore all 28 gates. The guide runs in your browser without a model download.

The command-line tool reads files and **never runs the model**. The optional [research recorder](tools/record_llama_math.py) runs a trusted local GGUF to collect answers separately.

**Alpha · 0.2.0** · [Quick start](#quick-start) · [Integrity checks](#inspect-and-compare) · [Research results](#what-the-arithmetic-pilot-found) · [Roadmap](#roadmap) · [Charts](#the-experiments-in-pictures) · [Format support](docs/FORMAT_SUPPORT.md)

> A scan with no findings cannot certify safety or publisher identity. Use a reference or digest from a trusted source to verify integrity. Weightscan does not open pickle checkpoints.

## Quick start

From a checkout with Python 3.9 or later, install Weightscan and its NumPy dependency.

```sh
python -m pip install .
weightscan --version
```

**Try it without downloading a model.** These examples use a temporary fixture and the recorded answers included in the repository.

```sh
python tools/demo_arithmetic.py
python tools/check_sensitivity_pilot.py --replication docs/pilot/replication
python tools/analyze_transfer.py --check
python tools/analyze_difficulty.py --check
```

The demo shows why a correct answer can still fail an audit. Both `512 × 252` and `504 × 256` give `129024`. Weightscan flags the calculator call that used the wrong inputs. The remaining commands recheck the recorded answers, hashes, scores and sensitivity maps. Rechecking the model bytes requires the [original checkpoints](docs/pilot/interaction/README.md#reproduce-the-runs-locally).

| What do you want to check? | Command | What to look for |
| --- | --- | --- |
| Does a file match a trusted digest? | [`scan`](#inspect-and-compare) | SHA-256, structural validity and findings |
| Which tensors changed? | [`diff`](#inspect-and-compare) | Missing names, layout differences and changed bytes |
| Does a model directory still match an approved snapshot? | [`inventory` and `verify`](#inventories-shards-and-manifests) | Exact sizes and hashes for listed files and indexes |
| Does a recorded calculation answer the question? | [`audit-math`](#audit-recorded-arithmetic) | Final answer, written steps and calculator inputs |
| Which questions changed after conversion? | [`compare-math`](#compare-checkpoints-and-arithmetic-regressions) | Gains and regressions by question ID |
| What changes when one or two tensors are restored? | [`map-sensitivity`](#map-sensitivity-to-one-restored-tensor) | Verified restorations and their effects on recorded answers |

## Inspect and compare

```sh
weightscan scan model.safetensors --json
weightscan scan model.gguf --verbose
weightscan diff approved.gguf candidate.gguf --json
```

If you have a trusted SHA-256 digest, set `EXPECTED_SHA256` to its 64 hexadecimal characters before running this check.

```sh
weightscan scan candidate.safetensors --expected-sha256 "$EXPECTED_SHA256"
```

Without a reference or expected digest, a scan can report both `no_indicators` and `no_reference`. The configured checks found nothing suspicious and file identity remains unverified.

`diff` and `scan --reference` compare the entire file by default. A change to any byte fails the integrity policy. Weightscan matches tensors by name, so a rename appears as a removal and an addition. For matching names, the report identifies changes to shape, storage type or bytes. It compares packed GGUF bytes directly.

| Option | When to use it |
| --- | --- |
| `--integrity-policy tensors` | Allow metadata, padding and container changes while requiring identical tensor names, types, shapes, lengths and bytes. The report still shows file hashes and metadata equality. |
| `--exploratory` | Inspect expected differences without failing on the reference difference alone. Configured indicators and a mismatched expected digest still fail the check. |

## Inventories, shards and manifests

```sh
weightscan inventory ./approved-models > approved-manifest.json
weightscan inventory ./model.safetensors.index.json > shard-manifest.json
weightscan verify approved-manifest.json --root ./approved-models --json
```

`inventory` accepts a model file, directory or sharded safetensors index. It recursively discovers supported files, validates shard names and optional total sizes, and records file and tensor hashes, layouts, findings and errors. Index files are hashed too. Members must stay within the local root, including when paths contain symlinks.

Keep the approved manifest in a trusted location. `verify` requires a complete manifest and checks the exact size and SHA-256 of each listed file. Extra files in the directory are allowed. Paths resolve relative to the manifest's directory unless you supply `--root`.

## What the arithmetic pilot found

A tensor is a named array of numbers. In this experiment, each restored tensor was one matrix of learned weights. We started with a four-bit copy of **Qwen2.5-0.5B-Instruct** and restored selected matrices from the original FP16 checkpoint. Weightscan checked that every other tensor matched the four-bit baseline.

The [single-tensor study](docs/pilot/sensitivity/README.md) tested **44 of 170** matrices changed by quantization. We then tested the feed-forward gates in blocks 0 and 11 separately and together. Each entry below counts correct direct answers with calculator access disabled.

| Question set | FP16 source | Q4_0 baseline | Gate 0 | Gate 11 | Both gates |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Original questions and easier controls](docs/pilot/interaction/controls.json) | 46/90 | 12/90 | 15/90 | 15/90 | 15/90 |
| [Earlier follow-up](docs/pilot/interaction/holdout.json) | 53/60 | 34/60 | 35/60 | 36/60 | 37/60 |
| [New validation questions](docs/pilot/interaction/interaction.json) | 99/120 | 36/120 | 36/120 | 38/120 | **44/120** |
| [Matched-control replication](docs/pilot/replication/pair-0-11-report.json) | 102/120 | 34/120 | 37/120 | 37/120 | **41/120** |

On the first set, both gates fixed the same three mistakes. On the first 120-question set, the pair fixed nine mistakes and lost one correct answer. **Five additions stumped the baseline and both single-gate models.** The pair solved all five. For example, the baseline and each single gate answered `28 + 21` with `28`. The pair answered `49`.

The first two sets informed the choice of gates. We fixed each subsequent set before testing it. The sets differ in difficulty, so compare models within a row. These scores measure direct answers and cannot establish how the model reasons.

**How far did the seven-answer gain carry?** On those same 120 replication questions, the 1.5B Q4_0 model gained one answer. Neither mixed-precision model gained any overall. Both mixed baselines already solved all eight problems the original pair had fixed. [Compare both model sizes and conversion recipes](docs/pilot/transfer/README.md).

**What changed on harder problems?** On [120 fresh questions](docs/pilot/difficulty/README.md), the same 1.5B mixed model went from **78 to 88 correct** with both gates restored. Gate 0 alone scored 84. On pure Q4_0 the pair went from 71 to 72, two behind gate 0 alone. The benefit of the second gate depended on the conversion and the questions.

[Read the interaction study](docs/pilot/interaction/README.md) · [Understand the original 20/60 score](docs/pilot/calibration.md)

## Roadmap

These proposed priorities focus first on validating the results. Release dates are open.

| Priority | Work | How to evaluate it |
| --- | --- | --- |
| Next | Validate the [1.5B gate map](docs/pilot/difficulty/README.md) | Freeze the candidate gates before collecting another set of answers. Test whether their gains persist across fresh questions and a second prompt. Report regressions and storage costs. |
| Next | Measure false alarms in the scanner | Expand the [pinned corpus](docs/corpus.json) across formats and quantizers. Report false positives per model and per GiB alongside detection rates on controlled changes. |
| Then | Extend the sensitivity map | Test the remaining 126 converted matrices in the pilot. Compare promising pairs with pairs that add the same number of bytes. Validate selections on fresh questions. |
| Later | Broaden local file support | Add numerical comparisons for more packed GGUF layouts and resolve local Ollama manifests. Test each against known files, malformed inputs and unsupported layouts. |

## The experiments in pictures

### Which matrices mattered most?

[![Sensitivity heatmap. Restoring the gate in block 0 or 11 added three correct answers. Restoring the token embedding lost four.](docs/pilot/sensitivity/map.png)](docs/pilot/sensitivity/map.png)

*Each cell shows the change from 12 correct answers on the 90-question set. A zero with an asterisk marks a gain and a loss that canceled out.* [Explore the single-tensor results](docs/pilot/sensitivity/README.md)

### When did the two gates work better together?

[![Answer comparison across the four runs. The pair solved five additions missed by the baseline and both single gates, but lost the correct answer to 46 × 4 from gate 11.](docs/pilot/interaction/interaction.png)](docs/pilot/interaction/interaction.png)

*These 13 questions out of 120 changed between correct and incorrect across the four runs. Bold numbers on cyan show correct answers. Dark cells show what the model answered incorrectly.* [Explore the paired results](docs/pilot/interaction/README.md)

### Did the result carry over to fresh questions?

[![Blocks 0 and 11 gained seven correct answers, compared with four, one and minus four for the matched controls.](docs/pilot/replication/comparison.png)](docs/pilot/replication/comparison.png)

*On 120 separate questions the target scored best among four equally sized pairs. The combined gain exceeded the sum of its individual gains by one answer, down from six in the earlier experiment.* [Read the replication study](docs/pilot/replication/README.md)

### Did it carry over to other models and conversions?

[![The pair gained seven correct answers on 0.5B Q4_0, one on 1.5B Q4_0 and zero on both mixed models.](docs/pilot/transfer/transfer.png)](docs/pilot/transfer/transfer.png)

*The target beat every matched control only on the original 0.5B Q4_0 conversion. The three follow-ups used the same 120 questions.* [Explore the transfer study](docs/pilot/transfer/README.md)

### Was a second gate worth the extra storage on harder questions?

[![On 120 harder problems, adding gate 11 to gate 0 gained four correct answers on mixed precision and lost two on pure Q4_0.](docs/pilot/difficulty/comparison.png)](docs/pilot/difficulty/comparison.png)

*The 1.5B study used separate questions to select difficulty. Each restored gate cost about 19.8 MB.* [Explore the 28-gate map and the matched controls](docs/pilot/difficulty/README.md)

## Audit recorded arithmetic

```sh
weightscan audit-math model.gguf --template > run.json
# Fill in the observed answers and any recorded steps or calculator calls.
weightscan audit-math model.gguf run.json
weightscan audit-math model.gguf run.json --require-calculator --json
```

The default template has six questions. Weightscan checks the model digest, final answers, supported written calculations and any supplied calculator calls. A matching digest links the record to a file. It cannot authenticate the recorder or prove which model or tool ran. The [arithmetic guide](docs/ARITHMETIC.md) covers input fields, larger question sets and evidence limits.

## Compare checkpoints and arithmetic regressions

```sh
weightscan compare-math before.gguf after.gguf \
  --before-run before.json --after-run after.json --json
```

Use two completed records with the same questions and settings. Weightscan matches questions by ID, checks both checkpoint digests and reports changed tensors. For supported layouts it measures numerical differences across each changed tensor.

In the [original pilot](docs/pilot/README.md), FP16 and Q8_0 answered the same 20 of 60 questions correctly, while 11 wrong answers changed. Q4_0 lost 17 of the original successes. The [comparison guide](docs/ARITHMETIC.md#compare-two-checkpoints) explains how to read the paired results.

## Map sensitivity to one restored tensor

Start each variant from the same converted baseline. Restore one named tensor from the source and record the answers for every checkpoint under the same conditions. The example compares two separate restorations.

```sh
weightscan map-sensitivity fp16.gguf q4.gguf \
  --source-run fp16.json --baseline-run q4.json --repeat-run repeat.json \
  --variant gate0.gguf gate0.json --variant gate11.gguf gate11.json
```

Weightscan identifies the restored tensor from the file contents and checks it against the source. The [sensitivity guide](docs/ARITHMETIC.md#map-single-tensor-sensitivity) explains which differences invalidate a comparison.

### Test two tensors together

Add `--pair both.gguf both.json --pair-repeat-run both-repeat.json` to the previous command. The joint checkpoint must restore exactly the two single targets and preserve the remaining baseline tensors and metadata. Use `--json` to see which gains overlap, which disappear and which occur only with the pair. The [interaction guide](docs/ARITHMETIC.md#test-two-tensors-together) defines the scores.

## Results and exit codes

| Command | Exit 0 | Exit 1 |
| --- | --- | --- |
| `scan`, `diff`, `inventory`, `verify` | Checks completed without configured indicators or integrity violations | An indicator or policy violation needs review |
| `audit-math` | Recorded answers and requested checks passed | Digest mismatch, wrong answer or evidence failure |
| `compare-math` | No regression or evidence failure | A previously correct answer became wrong or an evidence check failed |
| `map-sensitivity` | The experiment passed validation, even if accuracy fell | Unused |

**Exit 2** takes precedence for invalid input, unsupported formats, incomplete analysis, exhausted budgets or other failures. For example, a mismatched checkpoint digest prevents scoring a paired comparison. For multiple files the tool returns the highest exit code.

`scan` and `verify` emit JSON arrays with one record per file. `diff` emits one object. `inventory` writes a manifest to standard output. Argument errors go to standard error. Scan reports use schema `1.0` and inventories use `weightscan-manifest-1`.

For automation, check `decision.exit_code` and `decision.reasons` in each scan, diff or verify record. Read `structural_status`, `analysis_status` and `integrity_status` separately. Under the tensor policy, `reference_hash_mismatch` can coexist with `tensor_match`. A supplied expected digest has its own result.

## Resource bounds

```sh
weightscan scan model.gguf --chunk-bytes 8388608 --max-header-bytes 100000000 \
  --max-bytes 1073741824 --max-seconds 60 --json
```

Weightscan hashes and compares tensors in chunks of 8 MiB by default. Memory use also depends on headers and report size. The default header limit is 100,000,000 bytes. GGUF parsing also limits nesting, array sizes and record counts.

Byte and time budgets apply per file for scanning and across the full experiment for `compare-math` and `map-sensitivity`. Processing bytes include hashes, tensor reads and rereads. Header parsing has a separate limit. Time checks occur between processing operations. Inventory discovery and index validation precede per-file budgets.

Use immutable snapshots. Detected changes in file identity, size or timestamps invalidate a scan. Concurrent changes can still escape detection.

## Indicators and limits

- **Header signatures** cover raw bytes, the lowest byte of multi-byte elements and the lowest two bytes of floating-point elements wider than two bytes. Packed GGUF storage gets raw-byte checks. The scanner never decompresses or executes payloads.
- **Reference differences** include changed byte and element counts, first and last differing offsets and, for supported floats, changes to sign, exponent and mantissa fields. Rounding can concentrate changes in low bytes. This pattern alone cannot establish hidden data.
- **Integer histograms** are descriptive by default. `--experimental-histogram` enables an uncalibrated entropy-ratio threshold of 0.97 for I8/U8 tensors of at least 1,024 bytes. Legitimate packed or uniform data can trigger it.
- **Bit-depth entropy** appears under `--verbose`. In the synthetic regression test it could not distinguish ordinary unquantized floats from floats with modified low bytes.

No population false-positive rate or steganalysis sensitivity has been established. A file can pass all configured checks and still contain hidden data or exhibit harmful behavior. See [format support](docs/FORMAT_SUPPORT.md) for the supported layouts.

<details>
<summary>Signature coverage and numerical sampling limits</summary>

Chunk overlap preserves checks across read boundaries. PE, ELF, ZIP, gzip and bzip2 candidates receive bounded header checks. PE confirmation uses a 512-byte window. Some short signatures use experimental heuristics. Confirmed findings are limited to 100 per tensor, stream and signature label. Exhaustion yields a partial report and exit 2.

Signatures in metadata, GGUF padding and trailing regions are outside the scan. Whole-file hashes include those bytes. Encryption, headerless data, sub-byte storage and unsupported layouts can evade signature checks. Even compressed data can retain a recognizable container header.

Verbose entropy uses up to the first 65,536 elements. The numerical sample in a reference diff covers up to 4,096 elements of the first differing chunk for F16, F32 and F64. It cannot bound error over the entire tensor. Packed equality uses encoded bytes. Numerical comparison in the research commands is available for the [documented types](docs/FORMAT_SUPPORT.md#gguf).

</details>

## Reproduce validation

```sh
python -B -m unittest discover -s tests -v
python -B tools/benchmark.py --mib 64 256 --chunk-mib 8
python -B tools/benchmark.py --mib 64 256 --chunk-mib 8 --different
python -B tools/evaluate_corpus.py /path/to/pre-downloaded/corpus
```

The tests generate isolated fixtures and need no model downloads. The optional benchmark uses the Unix `resource` module. The corpus evaluator requires the files listed in [docs/corpus.json](docs/corpus.json). It checks pinned hashes and expected tensor counts offline. Download the files separately using the listed names.

Development tools are available through `python -m pip install '.[dev]'`. The [CI workflow](.github/workflows/ci.yml) builds distributions and tests the installed wheel outside the source checkout on Python 3.9–3.13.

<details>
<summary>Recorded memory and parser checks</summary>

A local macOS/ARM64 run on October 18, 2026 used Python 3.9.6, NumPy 2.0.2, sparse zero-filled F32 fixtures and 8 MiB chunks.

| Tensor size | Self-comparison peak RSS | Time | Every lowest byte changed, peak RSS | Time |
| --- | ---: | ---: | ---: | ---: |
| 64 MiB | 60.86 MiB | 1.45 s | 86.28 MiB | 1.76 s |
| 256 MiB | 61.16 MiB | 5.79 s | 86.23 MiB | 6.98 s |

These single runs measure resource use under controlled conditions. Both pinned GGUF files completed self-comparison with all 48 and 57 tensors respectively, including packed tensors. Neither triggered a configured indicator. Two files cannot establish a general detection rate.

</details>

[Repository](https://github.com/burkesquires/weightscan) · [Issues](https://github.com/burkesquires/weightscan/issues) · [MIT license](LICENSE)

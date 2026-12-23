# Weightscan

Offline integrity verification and experimental inspection of **safetensors and GGUF model artifacts**. Weightscan validates file structure, hashes files and tensors, reports exact checkpoint differences, and searches selected byte layouts for recognizable headers. The CLI works offline without running a model. An optional research script runs a local GGUF to collect arithmetic records.

Version 0.2.0 is alpha software. A completed scan with no indicators **does not establish safety**, absence of hidden data, or publisher authenticity. Hidden data, unsafe deserialization, and trained behavioral backdoors are different threats. Weightscan can check externally recorded arithmetic. It cannot infer how a model reasoned from a weight file or inspect pickle formats.

## Install

Python 3.9+ and NumPy are required. From this repository:

```sh
python -m pip install .
weightscan --version
```

Development tools are available through `python -m pip install '.[dev]'`.

## Inspect and compare

```sh
weightscan scan model.safetensors --json
weightscan scan model.gguf --verbose
weightscan diff approved.gguf candidate.gguf --json
weightscan scan candidate.safetensors --expected-sha256 YOUR_TRUSTED_64_HEX_DIGEST
```

`diff` and `scan --reference` use **exact file integrity** by default. Any file-byte difference is a policy violation, even if the tensor bytes are unchanged. Added, removed, renamed, reshaped, retyped and byte-modified tensors are reported separately. Packed GGUF tensors support exact raw comparison without decoding their quantized values.

Use `--integrity-policy tensors` to permit container reserialization and metadata changes while requiring identical tensor names, dtypes, shapes, lengths and bytes. Metadata equality and file hashes remain visible. This policy deliberately excludes GGUF padding and other non-tensor bytes. `--exploratory` reports reference differences without failing policy on those differences; configured suspicious indicators still return 1. A supplied expected SHA-256 remains an exact requirement.

Obtain reference files and expected digests through a trusted channel. Computing a hash of an untrusted download identifies those bytes; it does not authenticate their publisher.

## Audit recorded arithmetic

A calculator can return the correct number for a different expression. Both `512 × 252` and `504 × 256` give `129024`. The experimental `audit-math` command checks the recorded inputs, arithmetic and final answer separately. It also compares the local file's SHA-256 with the digest in the run record.

```sh
# Run a synthetic example from the repository without downloading a model
python tools/demo_arithmetic.py

# Create a blank six-question record for a specific model
weightscan audit-math model.gguf --template > run.json

# Fill in observed answers and any recorded equations or calculator calls first
weightscan audit-math model.gguf run.json
weightscan audit-math model.gguf run.json --require-calculator --json
```

An answer alone leaves its method unknown. Weightscan checks what the record says and cannot establish that a particular model or tool ran. Use [the arithmetic audit guide](docs/ARITHMETIC.md) for the input format, examples, supported derivations and limits.

## Compare checkpoints and arithmetic regressions

```sh
weightscan compare-math before.gguf after.gguf \
  --before-run before.json --after-run after.json --json
```

Compare two model files with their recorded answers after quantization or fine-tuning. Weightscan verifies both digests, pairs the same questions by ID and lists changed tensors. An improvement on one question cannot conceal a regression on another. For supported layouts it measures the numerical difference across each changed tensor.

In the [Qwen2.5 pilot](docs/pilot/README.md), FP16 and eight-bit weights each answered the same 20 of 60 questions correctly. Eleven wrong answers changed. Four-bit weights lost 17 of those correct answers. The pilot includes the recorded answers, two single-tensor controls, and reproduction commands. The [comparison guide](docs/ARITHMETIC.md#compare-two-checkpoints) covers input requirements and exit codes.

## Map sensitivity to one restored tensor

Which weights matter for a particular set of answers? Restore one named tensor from the source in each copy of the converted model, record the answers externally, then run the offline check.

```sh
weightscan map-sensitivity fp16.gguf q4.gguf \
  --source-run fp16.json --baseline-run q4.json --repeat-run repeat.json \
  --variant gate0.gguf gate0.json --variant gate11.gguf gate11.json
```

The [Qwen sensitivity map](docs/pilot/sensitivity/README.md) covers 44 individual restorations and a separate test of the two leading matrices on fresh questions. The [command guide](docs/ARITHMETIC.md#map-single-tensor-sensitivity) explains the checks, score changes and limits. This experimental command exits 0 for a valid experiment even if a restoration hurts accuracy.

## Inventories, shards and manifests

```sh
weightscan inventory ./approved-models > approved-manifest.json
weightscan inventory ./model.safetensors.index.json > shard-manifest.json
weightscan verify approved-manifest.json --root ./approved-models --json
```

`inventory` accepts a model file, a directory, or a sharded safetensors index. Directories recursively include `.safetensors` and `.gguf` files and validate all `.safetensors.index.json` files. Every indexed shard must exist; shard tensor names and optional `total_size` must match the index. Paths are local and relative, and traversal or symlinks escaping the root are rejected. Network retrieval and Ollama manifest resolution are not implemented.

Inventories contain file and per-tensor hashes, shapes, types, indicator reports and errors. Index files are also hashed. Save an approved manifest through your trusted process; `verify` requires every listed file and checks its exact size and SHA-256. Verification checks listed members and does not reject additional files in the directory. By default, member paths resolve relative to the manifest's directory; use `--root` when storing the manifest elsewhere. An incomplete inventory cannot serve as an approved manifest.

## Results and exit codes

| Exit | Meaning |
| --- | --- |
| 0 | All requested analyses completed without configured indicators or integrity policy violations |
| 1 | Configured indicators or an integrity policy violation |
| 2 | Invalid, unsupported, incomplete, resource-limited or failed analysis; takes precedence over 1 |

Scan JSON is an array with one record per requested file, including failures. Diff JSON is one record. Verify JSON is an array. Scan reports use `schema_version: "1.0"`; inventories use `weightscan-manifest-1`. JSON stdout contains results, including error details. Argument syntax errors use argparse's stderr and exit 2.

Each `scan`, `diff` and `verify` record explains the result in `decision.exit_code` and `decision.reasons`. For example, `no_reference` and `no_indicators` together mean that the configured checks found nothing and file integrity remains unverified. Under the tensor policy, `reference_hash_mismatch` can coexist with `tensor_match`. If you supply both a reference and a digest, `reference_matches` and `expected_hash_matches` show each check separately. A failed expected digest always fails policy. The command returns the largest per-file exit code.

Each scan record separates `structural_status` (`valid`, `invalid`, `unsupported`, `unknown`), `analysis_status` (`complete`, `partial`, `failed`) and `integrity_status` (`identical`, `different`, `incomplete`, `no_reference`). Format support and skipped checks remain explicit. Reports include tool/detector versions, hashes, comparison counts, missing name sets, metadata equality, tensor byte counts, physical signature offsets and reconstructed-stream offsets. Terminal output escapes untrusted names and paths.

## Resource bounds

```sh
weightscan scan model.gguf --chunk-bytes 8388608 --max-header-bytes 100000000 \
  --max-bytes 1073741824 --max-seconds 60 --json
```

Tensor scanning, hashing and reference comparison use bounded chunks, defaulting to 8 MiB. Working memory depends on the chunk size, bounded header data and report size, rather than the largest tensor. Descriptive entropy uses at most the first 65,536 elements, with sampling before masking and histograms over observed values. Headers default to a 100,000,000-byte limit; GGUF has explicit nesting, array and record count limits.

Byte/time budgets apply per model file for scanning and across the entire experiment for `compare-math` and `map-sensitivity`. Processing bytes include full-file hashes, tensor reads and reference rereads. Header parsing has a separate budget. Time checks are cooperative between bounded processing operations. Inventory discovery/index validation occurs before per-file scan budgets. Confirmed signatures are limited to 100 per tensor, reconstruction stream and signature label. Exhausting this report limit produces partial status and exit 2. Candidate signature prefixes are never silently capped.

Use immutable file snapshots. Changes observed in file identity, size or timestamps during scanning invalidate completion; this is not a filesystem transaction or protection against an adversary manipulating the filesystem concurrently.

## Indicators and limits

- **Header signatures:** raw tensor bytes, the lowest byte per element, and the lowest two bytes of floating-point elements wider than two bytes. Chunk overlap preserves signatures and bounded confirmation windows across chunk boundaries. GGUF packed data gets raw-byte scanning, without unsupported element reconstruction. PE, ELF, ZIP, gzip and bzip2 have bounded header checks. Some other short signatures retain an experimental generic heuristic; these are indicators, not validated embedded files. PE confirmation is limited to a 512-byte window. No payload is decompressed or executed.
- **Exact reference comparison:** all differences fail the default integrity policy. A low-byte concentration indicator is reported separately for supported floats. Benign one-ULP or rounding changes can exhibit this pattern; it is not proof of steganography. Highest-byte equality does not establish full exponent equality or numerical equivalence. Diffs include changed-byte/element counts, first/last changed byte offsets relative to the tensor, complete sign/exponent/mantissa field fractions, and a bounded numerical sample for F16/F32/F64. The numerical sample covers up to 4,096 elements of the first differing chunk and is not a whole-tensor error bound. Packed byte comparisons provide equality without quantizer-specific interpretation.
- **Integer byte histograms:** descriptive by default. `--experimental-histogram` enables the uncalibrated 0.97 entropy-ratio threshold for I8/U8 tensors with at least 1,024 bytes. Legitimate uniform or packed-code storage can trigger it. Dtype alone does not establish a quantizer or an expected distribution.
- **Bit-depth entropy:** descriptive only under `--verbose`. It does **not** discriminate unmodified and low-byte-modified unquantized floats in the retained synthetic experiment. The negative-result regression remains part of the test suite.

Encryption, headerless data, sub-byte embeddings and unsupported reconstruction layouts can evade signature checks. Compression can retain recognizable container headers (gzip is one example). Signatures inside metadata and GGUF non-tensor padding/trailing regions are not scanned; those ranges are reported and covered by exact file hashing. A complete result means the configured checks completed within their stated scope, not exhaustive detection coverage.

No population false-positive rate or steganalysis sensitivity is established. Synthetic controls and two real GGUF parser controls are not a representative model corpus. Quantizer-aware calibration, holdout evaluation, additional storage layouts and safe Ollama resolution remain future work. See [format support](docs/FORMAT_SUPPORT.md).

## Reproduce validation

```sh
python -B -m unittest discover -s tests -v
python -B tools/benchmark.py --mib 64 256 --chunk-mib 8
python -B tools/benchmark.py --mib 64 256 --chunk-mib 8 --different
python -B tools/evaluate_corpus.py /path/to/pre-downloaded/corpus
```

Tests generate isolated temporary fixtures, including malformed inputs and harmless signature content. They cover parser metadata types, exact tensor spans, reference differences, boundary reconstruction, partial results, JSON failures, trusted manifests and shard path safety. The reference-pattern test uses a genuinely header-free controlled alteration. `.github/workflows/ci.yml` builds distributions and tests the installed wheel outside the source checkout on Python 3.9–3.13.

The offline corpus evaluator uses the exact artifact hashes and expected tensor counts in [docs/corpus.json](docs/corpus.json). Source URLs are retrieval hints; hashes pin the expected content. Download files separately under the listed names; evaluation never downloads or executes them. Routine CI uses generated fixtures and requires no model downloads.

A local macOS/ARM64, Python 3.9.6, NumPy 2.0.2 run on October 18, 2026 measured exact self-comparison of zero-filled sparse F32 fixtures at 60.86 MiB peak RSS for a 64 MiB tensor and 61.16 MiB for a 256 MiB tensor, using 8 MiB chunks (1.45 and 5.79 seconds). A second run changing every lowest float byte used 86.28 and 86.23 MiB peak RSS at those sizes (1.76 and 6.98 seconds). These are single-run scale controls, not performance guarantees or detection accuracy evidence. Both pinned GGUF controls parsed and completed self-comparison: 48/48 and 57/57 tensors, including all packed tensors, with no configured indicators in those runs.

[Repository](https://github.com/burkesquires/weightscan) · [Issues](https://github.com/burkesquires/weightscan/issues) · MIT license

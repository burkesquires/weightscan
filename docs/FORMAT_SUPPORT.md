# Format and coverage contract

All supported files remain offline data. Parsers validate complete tensor tables before returning any tensor reference. Unknown storage layouts return unsupported status, not inferred spans.

## Safetensors

Supported byte-addressed types: F64, F32, F16, BF16, F8_E4M3, F8_E4M3FN, F8_E5M2, signed/unsigned 8/16/32/64-bit integers and BOOL. Unknown/sub-byte dtypes are explicitly unsupported.

Validation includes duplicate JSON keys at every nesting level, metadata string values, tensor schema, nonnegative integer dimensions and offsets, shape-derived byte lengths, bounds, no overlaps or holes, and no unindexed trailing data. Scalars, empty tensors, empty tensor maps and offset ordering independent of header ordering are supported. Reads require exact lengths. Safetensors storage is interpreted as little endian for descriptive float bit operations.

## GGUF

Little-endian versions 2 and 3 are supported. Other versions and big-endian GGUF return unsupported. All scalar metadata types, strings and bounded arrays are parsed. Alignment must be a positive power of two and encoded as UINT32. Tensor names must be unique; dimensions, block divisibility, relative alignment, byte bounds and overlap are validated independently of record order. Tensor spans exclude padding. Header alignment gaps, inter-tensor gaps and trailing regions are reported separately.

| GGML type code | Storage | Elements/block | Bytes/block |
| --- | --- | ---: | ---: |
| 0 | F32 | 1 | 4 |
| 1 | F16 | 1 | 2 |
| 2 | Q4_0 | 32 | 18 |
| 3 | Q4_1 | 32 | 20 |
| 6 | Q5_0 | 32 | 22 |
| 7 | Q5_1 | 32 | 24 |
| 8 | Q8_0 | 32 | 34 |
| 9 | Q8_1 | 32 | 36 |
| 10 | Q2_K | 256 | 84 |
| 11 | Q3_K | 256 | 110 |
| 12 | Q4_K | 256 | 144 |
| 13 | Q5_K | 256 | 176 |
| 14 | Q6_K | 256 | 210 |
| 15 | Q8_K | 256 | 292 |
| 24–28 | I8/I16/I32/I64/F64 | 1 | 1/2/4/8/8 |
| 30 | BF16 | 1 | 2 |

These packed block sizes follow upstream GGML structures, including their scale fields. Unsupported IQ, ternary, newer floating-point and other quantizers fail explicitly. Exact equality and hashes operate over validated encoded bytes. Packed reference diff fractions describe encoded bytes.

`compare-math` and `map-sensitivity` decode values for numerical comparison. They support F16, BF16, F32, F64 and GGML Q4_0 and Q8_0, using the [GGML decoding rules](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-quants.c). Q4_0 stores the first 16 values in the low nibbles and the next 16 in the high nibbles. Q8_0 uses 32 signed bytes. Both apply a little-endian FP16 scale. Other layouts retain raw comparison and explicitly report unavailable numerical metrics. Across different container formats, multidimensional tensors require a known axis mapping for numerical comparisons, which this version does not assume.

## Sources checked

- [GGUF specification](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md)
- [GGML encoded block definitions](https://github.com/ggml-org/ggml/blob/master/src/ggml-common.h)
- [Safetensors format and implementation overview](https://github.com/huggingface/safetensors)
- [Gzip header, RFC 1952](https://www.rfc-editor.org/rfc/rfc1952)

Specifications and block definitions were checked during this implementation. Tests encode independent expected scalar/block sizes. Real-artifact content hashes, expected counts and test roles are recorded in the corpus manifest; a floating source URL is not used as an integrity identity.

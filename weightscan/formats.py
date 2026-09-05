"""Pure-python, dependency-free parsers for safetensors and GGUF headers.

Both formats are designed to be pure data (no code execution on load), which is
exactly why they're the ones worth statistically auditing -- there's no "just don't
unpickle it" fix here, because there's no deserialization step to refuse. The only
way to check them is to look at the numbers.

Neither parser loads tensor data eagerly. `TensorRef.read()` seeks and reads only
that tensor's byte range, so scanning a 70B-parameter model doesn't require 140GB
of RAM.
"""
from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Iterator, Optional


# --- shared tensor representation -------------------------------------------------

# Field widths for IEEE-754-family float layouts we know how to bit-plane-analyze.
# (sign_bits, exponent_bits, mantissa_bits) -- mantissa_bits is what matters for the
# bit-depth curve; sign+exponent together make up the rest of itemsize*8 bits.
FLOAT_LAYOUTS = {
    "F64": (1, 11, 52),
    "F32": (1, 8, 23),
    "F16": (1, 5, 10),
    "BF16": (1, 8, 7),
    # F8 variants (E4M3/E5M2) have too few mantissa bits for a meaningful bit-depth
    # curve (3-2 bits total) -- we still magic-scan them, just skip entropy analysis.
    "F8_E4M3": (1, 4, 3),
    "F8_E5M2": (1, 5, 2),
}

ITEMSIZE = {
    "F64": 8, "F32": 4, "F16": 2, "BF16": 2,
    "F8_E4M3": 1, "F8_E5M2": 1,
    "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1,
    "BOOL": 1,
}


@dataclass
class TensorRef:
    name: str
    dtype: str          # normalized to the keys above
    shape: tuple
    offset: int         # absolute byte offset into the file
    nbytes: int
    file_path: Path

    @property
    def itemsize(self) -> Optional[int]:
        return ITEMSIZE.get(self.dtype)

    @property
    def numel(self) -> int:
        n = 1
        for d in self.shape:
            n *= d
        return n

    def read(self) -> bytes:
        with open(self.file_path, "rb") as f:
            f.seek(self.offset)
            return f.read(self.nbytes)


# --- safetensors --------------------------------------------------------------------
# Format: 8-byte little-endian header length N, then N bytes of JSON, then raw tensor
# data. JSON maps tensor name -> {"dtype", "shape", "data_offsets": [start, end]},
# offsets are relative to the end of the header. A "__metadata__" key is a plain dict
# of strings, not a tensor. Spec: https://github.com/huggingface/safetensors

def iter_tensors_safetensors(path: Path) -> Iterator[TensorRef]:
    with open(path, "rb") as f:
        header_len_bytes = f.read(8)
        if len(header_len_bytes) < 8:
            raise ValueError(f"{path}: too small to be a safetensors file")
        (header_len,) = struct.unpack("<Q", header_len_bytes)
        file_size = path.stat().st_size
        if header_len <= 0 or 8 + header_len > file_size:
            raise ValueError(f"{path}: implausible safetensors header length ({header_len})")
        header_json = f.read(header_len)
        try:
            header = json.loads(header_json)
        except json.JSONDecodeError as e:
            raise ValueError(f"{path}: safetensors header is not valid JSON: {e}") from e
        data_start = 8 + header_len

    for name, info in header.items():
        if name == "__metadata__":
            continue
        dtype = info["dtype"]
        shape = tuple(info["shape"])
        start, end = info["data_offsets"]
        yield TensorRef(
            name=name,
            dtype=dtype,
            shape=shape,
            offset=data_start + start,
            nbytes=end - start,
            file_path=path,
        )


# --- GGUF -----------------------------------------------------------------------------
# Format: magic "GGUF", uint32 version, uint64 tensor_count, uint64 metadata_kv_count,
# then metadata_kv_count key/value pairs, then tensor_count tensor-info records, then
# tensor data (aligned per the "general.alignment" metadata key, default 32).
# Spec: https://github.com/ggml-org/ggml/blob/master/docs/gguf.md
#
# GGUF's own quantized types (Q4_0, Q8_0, K-quants, ...) pack multiple values with
# shared per-block scale factors -- not a simple "N bytes per element" float layout,
# so we don't attempt bit-plane analysis on them. We still parse them (for the magic
# scan and to report what's in the file); only F32/F16/BF16 tensors get the full
# statistical treatment.

_GGUF_MAGIC = b"GGUF"

_GGUF_TYPE_SIZES = {
    0: 1, 1: 1, 2: 1, 3: 2, 4: 1, 5: 2, 6: 4, 7: 4, 10: 8, 11: 8, 12: 8,
}  # gguf scalar metadata value type -> byte size, for the fixed-width ones

_GGUF_TENSOR_DTYPE_NAMES = {
    0: "F32", 1: "F16", 24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64", 30: "BF16",
}


class _Reader:
    """Small forward-only binary reader with the primitives GGUF headers need."""

    def __init__(self, f: BinaryIO):
        self.f = f

    def bytes(self, n: int) -> bytes:
        b = self.f.read(n)
        if len(b) < n:
            raise ValueError("unexpected end of file while parsing GGUF header")
        return b

    def u8(self) -> int:
        return self.bytes(1)[0]

    def u32(self) -> int:
        return struct.unpack("<I", self.bytes(4))[0]

    def i32(self) -> int:
        return struct.unpack("<i", self.bytes(4))[0]

    def u64(self) -> int:
        return struct.unpack("<Q", self.bytes(8))[0]

    def i64(self) -> int:
        return struct.unpack("<q", self.bytes(8))[0]

    def f32(self) -> float:
        return struct.unpack("<f", self.bytes(4))[0]

    def f64(self) -> float:
        return struct.unpack("<d", self.bytes(8))[0]

    def gguf_string(self) -> str:
        n = self.u64()
        return self.bytes(n).decode("utf-8", errors="replace")

    def skip_metadata_value(self, value_type: int) -> None:
        # value_type codes per GGUF spec section "General Structure"
        if value_type == 8:  # STRING
            self.gguf_string()
        elif value_type == 9:  # ARRAY
            elem_type = self.u32()
            count = self.u64()
            for _ in range(count):
                self.skip_metadata_value(elem_type)
        elif value_type in _GGUF_TYPE_SIZES:
            self.bytes(_GGUF_TYPE_SIZES[value_type])
        else:
            raise ValueError(f"unknown GGUF metadata value type {value_type}")


def iter_tensors_gguf(path: Path) -> Iterator[TensorRef]:
    with open(path, "rb") as fh:
        r = _Reader(fh)
        magic = r.bytes(4)
        if magic != _GGUF_MAGIC:
            raise ValueError(f"{path}: not a GGUF file (bad magic {magic!r})")
        version = r.u32()
        if version < 2:
            raise ValueError(f"{path}: unsupported GGUF version {version}")
        tensor_count = r.u64()
        kv_count = r.u64()

        alignment = 32
        for _ in range(kv_count):
            key = r.gguf_string()
            value_type = r.u32()
            if key == "general.alignment" and value_type == 4:  # UINT32
                alignment = r.u32()
            else:
                r.skip_metadata_value(value_type)

        infos = []
        for _ in range(tensor_count):
            name = r.gguf_string()
            n_dims = r.u32()
            shape = tuple(r.u64() for _ in range(n_dims))
            ggml_type = r.u32()
            rel_offset = r.u64()
            infos.append((name, shape, ggml_type, rel_offset))

        header_end = fh.tell()
        data_start = ((header_end + alignment - 1) // alignment) * alignment
        file_size = path.stat().st_size

    for i, (name, shape, ggml_type, rel_offset) in enumerate(infos):
        dtype = _GGUF_TENSOR_DTYPE_NAMES.get(ggml_type, f"GGML_TYPE_{ggml_type}")
        abs_offset = data_start + rel_offset
        # nbytes: distance to the next tensor's offset, or EOF for the last one.
        if i + 1 < len(infos):
            next_abs = data_start + infos[i + 1][3]
            nbytes = next_abs - abs_offset
        else:
            nbytes = file_size - abs_offset
        yield TensorRef(
            name=name, dtype=dtype, shape=shape,
            offset=abs_offset, nbytes=nbytes, file_path=path,
        )


def sniff_and_iter(path: Path) -> Iterator[TensorRef]:
    """Dispatch on file contents (not just extension -- .bin could be either)."""
    with open(path, "rb") as f:
        head = f.read(4)
    if head == _GGUF_MAGIC:
        yield from iter_tensors_gguf(path)
        return
    # safetensors has no magic bytes; its first 8 bytes are a header length that
    # must be small relative to the file and must decode as JSON right after.
    try:
        yield from iter_tensors_safetensors(path)
        return
    except Exception as e:
        raise ValueError(
            f"{path}: not recognized as GGUF or safetensors ({e}). "
            "Pickle-based files (.bin/.pt/.ckpt) aren't handled here -- "
            "use picklescan/modelscan for those."
        ) from e

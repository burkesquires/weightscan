"""Validated, bounded header parsers. Tensor bytes are never executed or decoded."""
from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Optional

MAX_HEADER_BYTES = 100_000_000
CHUNK_BYTES = 8 * 1024 * 1024
FLOAT_LAYOUTS = {"F64": (1, 11, 52), "F32": (1, 8, 23), "F16": (1, 5, 10),
                 "BF16": (1, 8, 7), "F8_E4M3": (1, 4, 3), "F8_E5M2": (1, 5, 2)}
ITEMSIZE = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2, "F8_E4M3": 1,
            "F8_E4M3FN": 1, "F8_E5M2": 1, "I64": 8, "I32": 4, "I16": 2,
            "I8": 1, "U64": 8, "U32": 4, "U16": 2, "U8": 1, "BOOL": 1}


class UnsupportedFormat(ValueError):
    """The storage layout cannot be validated by this version."""


class ResourceLimit(ValueError):
    """A configured parser or scan budget was exhausted."""


@dataclass
class TensorRef:
    name: str
    dtype: str
    shape: tuple
    offset: int
    nbytes: int
    file_path: Path

    @property
    def itemsize(self) -> Optional[int]:
        return ITEMSIZE.get(self.dtype)

    @property
    def numel(self) -> int:
        return math.prod(self.shape)

    def chunks(self, chunk_bytes: int = CHUNK_BYTES) -> Iterator[bytes]:
        if chunk_bytes <= 0:
            raise ValueError("chunk size must be positive")
        with open(self.file_path, "rb") as f:
            f.seek(self.offset)
            remaining = self.nbytes
            while remaining:
                size = min(remaining, chunk_bytes)
                data = f.read(size)
                if len(data) != size:
                    raise ValueError(f"short tensor read: {self.name!r}")
                remaining -= size
                yield data

    def read(self) -> bytes:
        return b"".join(self.chunks())


@dataclass
class ParsedFile:
    format: str
    tensors: list
    metadata: dict = field(default_factory=dict)
    non_tensor_ranges: list = field(default_factory=list)
    gguf_metadata_end: int = 0


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key!r}")
        result[key] = value
    return result


def _integer(value):
    return type(value) is int and value >= 0


def parse_safetensors(path: Path, max_header_bytes=MAX_HEADER_BYTES) -> ParsedFile:
    file_size = path.stat().st_size
    with path.open("rb") as f:
        prefix = f.read(8)
        if len(prefix) != 8:
            raise ValueError("truncated safetensors length")
        length = struct.unpack("<Q", prefix)[0]
        if length > max_header_bytes:
            raise ResourceLimit("safetensors header exceeds byte budget")
        if length == 0 or length > file_size - 8:
            raise ValueError("invalid safetensors header length")
        raw = f.read(length)
    if not raw.startswith(b"{"):
        raise ValueError("safetensors header must start with '{'")
    header = json.loads(raw, object_pairs_hook=unique_object)
    if not isinstance(header, dict):
        raise ValueError("safetensors header must be an object")
    metadata = header.pop("__metadata__", {})
    if not isinstance(metadata, dict) or any(not isinstance(v, str) for v in metadata.values()):
        raise ValueError("safetensors metadata must map strings to strings")
    start = 8 + length
    tensors = []
    for name, info in header.items():
        if not isinstance(info, dict) or set(info) != {"dtype", "shape", "data_offsets"}:
            raise ValueError(f"invalid tensor schema: {name!r}")
        dtype, shape, offsets = info["dtype"], info["shape"], info["data_offsets"]
        if not isinstance(dtype, str) or dtype not in ITEMSIZE:
            raise UnsupportedFormat(f"unsupported safetensors dtype: {dtype!r}")
        if not isinstance(shape, list) or len(shape) > 64 or not all(_integer(d) for d in shape):
            raise ValueError(f"invalid tensor shape: {name!r}")
        if not isinstance(offsets, list) or len(offsets) != 2 or not all(_integer(v) for v in offsets):
            raise ValueError(f"invalid tensor offsets: {name!r}")
        a, b = offsets
        if a > b or b > file_size - start or b - a != math.prod(shape) * ITEMSIZE[dtype]:
            raise ValueError(f"tensor size/offset mismatch: {name!r}")
        tensors.append(TensorRef(name, dtype, tuple(shape), start + a, b - a, path))
    cursor = start
    for tensor in sorted(tensors, key=lambda t: (t.offset, t.nbytes)):
        if tensor.offset != cursor:
            raise ValueError("safetensors contains a hole or overlap")
        cursor += tensor.nbytes
    if cursor != file_size:
        raise ValueError("safetensors contains unindexed trailing data")
    return ParsedFile("safetensors", tensors, metadata)


_GGUF_MAGIC = b"GGUF"
_GGUF_TYPE_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
_GGUF_META_FORMAT = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f",
                     7: "?", 10: "Q", 11: "q", 12: "d"}
_GGUF_TENSOR_DTYPE_NAMES = {0: "F32", 1: "F16", 24: "I8", 25: "I16", 26: "I32",
                            27: "I64", 28: "F64", 30: "BF16"}
# ggml block element count and encoded byte count. Unknown types fail explicitly.
_GGML_BLOCKS = {2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24),
                8: (32, 34), 9: (32, 36), 10: (256, 84), 11: (256, 110),
                12: (256, 144), 13: (256, 176), 14: (256, 210), 15: (256, 292)}


class _Reader:
    def __init__(self, f, max_header_bytes):
        self.f = f
        self.limit = min(max_header_bytes, f.seek(0, 2))
        f.seek(0)
        self.max_header_bytes = max_header_bytes

    def bytes(self, n):
        if n < 0 or n > self.limit - self.f.tell():
            if self.limit == self.max_header_bytes:
                raise ResourceLimit("GGUF header exceeds byte budget")
            raise ValueError("truncated GGUF header")
        data = self.f.read(n)
        if len(data) != n:
            raise ValueError("truncated GGUF header")
        return data

    def u32(self):
        return struct.unpack("<I", self.bytes(4))[0]

    def u64(self):
        return struct.unpack("<Q", self.bytes(8))[0]

    def gguf_string(self):
        return self.bytes(self.u64()).decode("utf-8")

    def metadata_value(self, kind, depth=0):
        if depth > 8:
            raise ResourceLimit("GGUF metadata nesting limit exceeded")
        if kind == 8:
            return self.gguf_string()
        if kind == 9:
            element, count = self.u32(), self.u64()
            if count > 1_000_000:
                raise ResourceLimit("GGUF metadata array limit exceeded")
            if element not in _GGUF_META_FORMAT and element not in (8, 9):
                raise ValueError(f"unknown GGUF metadata type {element}")
            return [self.metadata_value(element, depth + 1) for _ in range(count)]
        if kind not in _GGUF_META_FORMAT:
            raise ValueError(f"unknown GGUF metadata type {kind}")
        data = self.bytes(_GGUF_TYPE_SIZES[kind])
        if kind == 7 and data not in (b"\0", b"\1"):
            raise ValueError("invalid GGUF boolean")
        value = struct.unpack("<" + _GGUF_META_FORMAT[kind], data)[0]
        if isinstance(value, float) and not math.isfinite(value):
            # Preserve a JSON-safe, deterministic representation of metadata.
            return repr(value)
        return value


def parse_gguf(path: Path, max_header_bytes=MAX_HEADER_BYTES) -> ParsedFile:
    with path.open("rb") as f:
        r = _Reader(f, max_header_bytes)
        if r.bytes(4) != _GGUF_MAGIC:
            raise UnsupportedFormat("unsupported GGUF byte order or magic")
        version = r.u32()
        if version not in (2, 3):
            raise UnsupportedFormat(f"unsupported GGUF version/byte order: {version}")
        count, kv_count = r.u64(), r.u64()
        if count > 1_000_000 or kv_count > 1_000_000:
            raise ResourceLimit("GGUF record count limit exceeded")
        metadata = {}
        for _ in range(kv_count):
            key, kind = r.gguf_string(), r.u32()
            if key in metadata:
                raise ValueError(f"duplicate GGUF metadata key: {key!r}")
            if key == "general.alignment" and kind != 4:
                raise ValueError("GGUF alignment must be UINT32")
            metadata[key] = r.metadata_value(kind)
        metadata_end = f.tell()
        alignment = metadata.get("general.alignment", 32)
        if not isinstance(alignment, int) or alignment <= 0 or alignment & (alignment - 1):
            raise ValueError("GGUF alignment must be a positive power of two")
        infos, names = [], set()
        for _ in range(count):
            name, dims = r.gguf_string(), r.u32()
            if name in names or not 1 <= dims <= 4:
                raise ValueError("duplicate tensor name or invalid GGUF dimension count")
            names.add(name)
            shape = tuple(r.u64() for _ in range(dims))
            if any(d == 0 for d in shape):
                raise ValueError("zero GGUF dimension")
            kind, offset = r.u32(), r.u64()
            dtype = _GGUF_TENSOR_DTYPE_NAMES.get(kind, f"GGML_TYPE_{kind}")
            if dtype in ITEMSIZE:
                block, size = 1, ITEMSIZE[dtype]
            elif kind in _GGML_BLOCKS:
                block, size = _GGML_BLOCKS[kind]
            else:
                raise UnsupportedFormat(f"unsupported GGML storage type {kind}")
            if shape[0] % block or offset % alignment:
                raise ValueError("GGUF tensor violates block size or alignment")
            infos.append((name, dtype, shape, offset, math.prod(shape) // block * size))
        header_end = f.tell()
    data_start = (header_end + alignment - 1) // alignment * alignment
    file_size = path.stat().st_size
    tensors = [TensorRef(n, d, s, data_start + o, b, path) for n, d, s, o, b in infos]
    cursor = header_end
    non_tensor_ranges = []
    for tensor in sorted(tensors, key=lambda t: t.offset):
        if tensor.offset < max(data_start, cursor) or tensor.offset + tensor.nbytes > file_size:
            raise ValueError("GGUF tensor overlap or out-of-bounds span")
        if tensor.offset > cursor:
            non_tensor_ranges.append((cursor, tensor.offset - cursor))
        cursor = tensor.offset + tensor.nbytes
    if cursor > file_size:
        raise ValueError("GGUF data out of bounds")
    if cursor < file_size:
        non_tensor_ranges.append((cursor, file_size - cursor))
    return ParsedFile("gguf", tensors, metadata, non_tensor_ranges, metadata_end)


def parse_file(path: Path, max_header_bytes=MAX_HEADER_BYTES) -> ParsedFile:
    path = Path(path)
    with path.open("rb") as f:
        head = f.read(4)
    if head == _GGUF_MAGIC:
        return parse_gguf(path, max_header_bytes)
    if head == b"FUGG":
        raise UnsupportedFormat("big-endian GGUF is unsupported")
    return parse_safetensors(path, max_header_bytes)


def iter_tensors_safetensors(path: Path) -> Iterator[TensorRef]:
    yield from parse_safetensors(Path(path)).tensors


def iter_tensors_gguf(path: Path) -> Iterator[TensorRef]:
    yield from parse_gguf(Path(path)).tensors


def sniff_and_iter(path: Path) -> Iterator[TensorRef]:
    yield from parse_file(Path(path)).tensors

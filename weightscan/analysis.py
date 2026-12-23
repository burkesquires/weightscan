"""Offline integrity comparison and experimental indicators; none certify safety."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional
import contextlib
import hashlib
import time

import numpy as np

from .formats import FLOAT_LAYOUTS, ITEMSIZE, TensorRef, CHUNK_BYTES, ResourceLimit

# --- magic-byte scan ----------------------------------------------------------------

MAGIC_SIGNATURES = {
    "PE/DOS executable (MZ)": [b"MZ"],
    "ELF executable": [b"\x7fELF"],
    "Mach-O executable": [
        b"\xfe\xed\xfa\xce", b"\xfe\xed\xfa\xcf", b"\xce\xfa\xed\xfe", b"\xcf\xfa\xed\xfe",
        b"\xca\xfe\xba\xbe",  # also Java class / Mach-O fat binary
    ],
    "ZIP archive": [b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08"],
    "GZIP archive": [b"\x1f\x8b"],
    "BZIP2 archive": [b"BZh"],
    "7-Zip archive": [b"7z\xbc\xaf\x27\x1c"],
    "RAR archive": [b"Rar!\x1a\x07"],
    "PDF": [b"%PDF-"],
    "Shell script shebang": [b"#!/bin/sh", b"#!/bin/bash", b"#!/usr/bin/env"],
}

# Short signatures require bounded structural confirmation.
def _confirm_pe(window: bytes) -> bool:
    if len(window) < 64:
        return False
    offset = int.from_bytes(window[60:64], "little")
    if offset < 64 or offset + 24 > len(window) or window[offset:offset + 4] != b"PE\0\0":
        return False
    machine = int.from_bytes(window[offset + 4:offset + 6], "little")
    sections = int.from_bytes(window[offset + 6:offset + 8], "little")
    return machine != 0 and 1 <= sections <= 96


def _confirm_zip(window: bytes) -> bool:
    if window.startswith(b"PK\x03\x04"):
        return (len(window) >= 30 and 10 <= int.from_bytes(window[4:6], "little") <= 63
                and int.from_bytes(window[8:10], "little") in (0, 8, 9, 12, 14, 93, 95, 98)
                and int.from_bytes(window[26:28], "little") > 0)
    if window.startswith(b"PK\x05\x06"):
        return len(window) >= 22 and window[4:8] == b"\0" * 4
    return len(window) >= 16


def _confirm_gzip(window: bytes) -> bool:
    # RFC 1952: byte 2 = compression method (8 = deflate, the only value in
    # practice), byte 3 = flags, top 3 bits of which are reserved-must-be-zero.
    return len(window) >= 10 and window[2] == 0x08 and (window[3] & 0xE0) == 0


_BZ2_PI_MAGIC = b"\x31\x41\x59\x26\x53\x59"


def _confirm_bzh(window: bytes) -> bool:
    # Accept the first block marker or empty-stream end marker, without decoding.
    return len(window) >= 10 and 0x31 <= window[3] <= 0x39 and window[4:10] in (_BZ2_PI_MAGIC, b"\x17\x72\x45\x38\x50\x90")


def _confirm_generic_structured(window: bytes) -> bool:
    # Legacy heuristic for remaining short signatures. It is not format validation;
    # coverage and false-positive rates have not been calibrated on a real corpus.
    if len(window) < 8:
        return False
    return window.count(0x00) >= 2


# Signatures without a format-specific confirmation function above fall back to the
# generic structural check for anything <=4 bytes (longer signatures are already
# not confirmed beyond their prefix; no population error rate is established).
_SHORT_SIGNATURE_CONFIRM = {
    b"\x1f\x8b": _confirm_gzip,
    b"BZh": _confirm_bzh,
}
_GENERIC_CONFIRM_MAX_LEN = 4


@dataclass
class MagicHit:
    label: str
    stream: str       # "raw bytes" or "low byte of each element"
    offset: int        # byte offset within that reconstructed stream
    file_offset: Optional[int] = None
    finding_id: str = "WS-SIGNATURE-001"


def _find_all(haystack: bytes, needle: bytes):
    start = 0
    while True:
        idx = haystack.find(needle, start)
        if idx == -1:
            return
        yield idx
        start = idx + 1


def iter_magic_hits(raw: bytes, low_byte_stream: Optional[bytes], stream_label_low: str):
    streams = [("raw bytes", raw)]
    if low_byte_stream is not None:
        streams.append((stream_label_low, low_byte_stream))

    for stream_name, data in streams:
        for label, sigs in MAGIC_SIGNATURES.items():
            for sig in sigs:
                for idx in _find_all(data, sig):
                    if sig == b"MZ":
                        window = data[idx: idx + 512]
                        if not _confirm_pe(window):
                            continue
                    elif sig.startswith(b"PK"):
                        if not _confirm_zip(data[idx:idx + 512]):
                            continue
                    elif sig == b"\x7fELF":
                        window = data[idx:idx + 16]
                        if (len(window) < 16 or window[4] not in (1, 2)
                                or window[5] not in (1, 2) or window[6] != 1
                                or window[9:16] != b"\0" * 7):
                            continue
                    elif sig in _SHORT_SIGNATURE_CONFIRM:
                        window = data[idx: idx + 12]
                        if not _SHORT_SIGNATURE_CONFIRM[sig](window):
                            continue
                    elif len(sig) <= _GENERIC_CONFIRM_MAX_LEN:
                        window = data[idx + len(sig): idx + len(sig) + 8]
                        if not _confirm_generic_structured(window):
                            continue
                    yield MagicHit(label=label, stream=stream_name, offset=idx)


def scan_magic_bytes(raw: bytes, low_byte_stream: Optional[bytes], stream_label_low: str) -> list:
    return list(iter_magic_hits(raw, low_byte_stream, stream_label_low))


# --- quantized-integer histogram shape --------------------------------------------

# Uncalibrated experimental threshold. A byte dtype alone does not identify a
# quantizer or justify assuming a peaked distribution. Disabled by default.
QUANTIZED_UNIFORMITY_ENTROPY_RATIO = 0.97


@dataclass
class HistogramResult:
    entropy_bits: float
    entropy_ratio: float   # entropy_bits / 8
    suspicious: bool
    reason: str


def int_histogram_anomaly(tensor: TensorRef, raw: bytes, experimental: bool = False) -> Optional[HistogramResult]:
    if tensor.dtype not in ("I8", "U8"):
        return None
    if len(raw) == 0:
        return None
    values = np.frombuffer(raw, dtype=np.uint8)
    counts = np.bincount(values, minlength=256).astype(np.float64)
    total = counts.sum()
    p = counts[counts > 0] / total
    entropy = float(-(p * np.log2(p)).sum())
    ratio = entropy / 8.0
    suspicious = experimental and len(raw) >= 1024 and ratio >= QUANTIZED_UNIFORMITY_ENTROPY_RATIO
    reason = ("Experimental byte histogram; uncalibrated for this storage layout. "
              "Uniform bytes can be legitimate and do not establish a payload.")

    return HistogramResult(entropy_bits=entropy, entropy_ratio=ratio, suspicious=suspicious, reason=reason)


# --- bit-depth curve (descriptive only -- see module docstring) ---------------------

CANDIDATE_K = [1, 2, 3, 4, 6, 8, 10, 12, 16, 20, 24]


@dataclass
class BitDepthPoint:
    k: int
    entropy_bits: float
    entropy_ratio: float    # 1.0 == perfectly uniform/random-looking at this depth


@dataclass
class BitDepthResult:
    dtype: str
    mantissa_bits: int
    curve: list   # list[BitDepthPoint]


def _shannon_entropy_of_values(values: np.ndarray, k: int) -> float:
    _, counts = np.unique(values, return_counts=True)
    counts = counts.astype(np.float64)
    total = counts.sum()
    if total == 0:
        return 0.0
    p = counts[counts > 0] / total
    return float(-(p * np.log2(p)).sum())


def bit_depth_curve(tensor: TensorRef, raw: bytes) -> Optional[BitDepthResult]:
    """Descriptive only. See module docstring -- this does NOT distinguish clean
    from tampered unquantized float tensors; it's kept for transparency and for
    the --verbose curve dump, not as a verdict."""
    layout = FLOAT_LAYOUTS.get(tensor.dtype)
    itemsize = ITEMSIZE.get(tensor.dtype)
    if layout is None or itemsize is None:
        return None
    _, _, mantissa_bits = layout
    if mantissa_bits < 4:
        return None

    int_dtype = {1: np.uint8, 2: np.uint16, 4: np.uint32, 8: np.uint64}[itemsize]
    usable = (len(raw) // itemsize) * itemsize
    if usable == 0:
        return None
    arr = np.frombuffer(raw[:usable], dtype=np.dtype(int_dtype).newbyteorder("<"))

    arr = arr[::max(1, (arr.size + 65535) // 65536)][:65536]
    curve = []
    for k in CANDIDATE_K:
        if k > mantissa_bits:
            break
        low_k = (arr & ((1 << k) - 1)).astype(np.int64)
        ent = _shannon_entropy_of_values(low_k, k)
        curve.append(BitDepthPoint(k=k, entropy_bits=ent, entropy_ratio=ent / k if k else 1.0))

    return BitDepthResult(dtype=tensor.dtype, mantissa_bits=mantissa_bits, curve=curve)


# --- exact reference comparison and separate exploratory classification -------------

@dataclass
class DiffResult:
    shape_or_dtype_mismatch: bool
    identical: bool
    byte_column_diff_fraction: list   # index i = fraction of elements differing in byte i (0=LSB)
    suspicious: bool
    reason: str
    changed_bytes: Optional[int] = None
    changed_elements: Optional[int] = None
    first_changed_byte: Optional[int] = None
    last_changed_byte: Optional[int] = None
    float_field_diff_fraction: dict = field(default_factory=dict)
    numerical_sample: dict = field(default_factory=dict)


class _DiffAccumulator:
    def __init__(self, tensor):
        self.tensor = tensor
        self.width = tensor.itemsize or 1
        self.counts = np.zeros(self.width, dtype=np.int64)
        self.changed_bytes = self.changed_elements = self.position = 0
        self.first = self.last = None
        self.fields = {"sign": 0, "exponent": 0, "mantissa": 0} if tensor.dtype in FLOAT_LAYOUTS else {}
        self.numerical_sample = {}

    def update(self, a, b):
        if len(a) != len(b):
            raise ValueError("reference chunk length mismatch")
        if a != b:
            mask = np.frombuffer(a, dtype=np.uint8) != np.frombuffer(b, dtype=np.uint8)
            self.counts += np.count_nonzero(mask.reshape(-1, self.width), axis=0)
            self.changed_bytes += int(np.count_nonzero(mask))
            self.changed_elements += int(np.count_nonzero(mask.reshape(-1, self.width).any(axis=1)))
            if self.first is None:
                self.first = self.position + int(np.argmax(mask))
            self.last = self.position + len(mask) - 1 - int(np.argmax(mask[::-1]))
            if self.fields:
                _, exponent, mantissa = FLOAT_LAYOUTS[self.tensor.dtype]
                dtype = np.dtype(f"<u{self.width}")
                xor = np.frombuffer(a, dtype=dtype) ^ np.frombuffer(b, dtype=dtype)
                self.fields["sign"] += int(np.count_nonzero(xor & (1 << (mantissa + exponent))))
                self.fields["exponent"] += int(np.count_nonzero(xor & (((1 << exponent) - 1) << mantissa)))
                self.fields["mantissa"] += int(np.count_nonzero(xor & ((1 << mantissa) - 1)))
                if not self.numerical_sample and self.tensor.dtype in ("F16", "F32", "F64"):
                    numeric_dtype = np.dtype(f"<f{self.width}")
                    aa = np.frombuffer(a, dtype=numeric_dtype)[:4096].astype(np.float64)
                    bb = np.frombuffer(b, dtype=numeric_dtype)[:4096].astype(np.float64)
                    finite = np.isfinite(aa) & np.isfinite(bb)
                    with np.errstate(over="ignore", invalid="ignore"):
                        delta = np.abs(aa[finite] - bb[finite])
                    maximum = float(delta.max()) if len(delta) else None
                    self.numerical_sample = {"scope": "first up to 4096 elements of first differing chunk",
                        "elements": len(aa), "finite_pairs": int(np.count_nonzero(finite)),
                        "max_absolute_difference": maximum if maximum is None or np.isfinite(maximum) else "overflow"}
        self.position += len(a)

    def finish(self):
        elements = max(1, self.tensor.nbytes // self.width)
        fractions = (self.counts / elements).tolist()
        suspicious = (bool(self.fields) and self.width > 1 and fractions[0] > .5 and fractions[-1] < .01)
        reason = "byte-identical" if not self.changed_bytes else "raw tensor bytes differ"
        if suspicious:
            reason += ("; changes concentrate in low bytes, also possible after benign numerical "
                       "rounding or one-ULP changes; this does not establish a hidden payload")
        return DiffResult(False, not self.changed_bytes, fractions, suspicious, reason,
                          self.changed_bytes, self.changed_elements, self.first, self.last,
                          {k: v / elements for k, v in self.fields.items()}, self.numerical_sample)


@dataclass
class ScanBudget:
    max_bytes: Optional[int] = None
    max_seconds: Optional[float] = None
    bytes_read: int = 0
    started: float = field(default_factory=lambda: time.monotonic())

    def consume(self, size=0):
        if self.max_seconds is not None and time.monotonic() - self.started >= self.max_seconds:
            raise ResourceLimit("scan time budget exhausted")
        if self.max_bytes is not None and self.bytes_read + size > self.max_bytes:
            raise ResourceLimit("scan byte budget exhausted")
        self.bytes_read += size


def hash_file(path, chunk_bytes, budget):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            budget.consume()
            chunk = f.read(chunk_bytes if budget.max_bytes is None else
                           min(chunk_bytes, max(1, budget.max_bytes - budget.bytes_read + 1)))
            if not chunk:
                break
            budget.consume(len(chunk))
            digest.update(chunk)
    return digest.hexdigest()


def stat_identity(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def read_chunks(tensor, chunk_bytes=CHUNK_BYTES, budget=None):
    with tensor.file_path.open("rb") as f:
        f.seek(tensor.offset)
        remaining = tensor.nbytes
        while remaining:
            size = min(remaining, chunk_bytes)
            if budget:
                budget.consume(size)
            chunk = f.read(size)
            if len(chunk) != size:
                raise ValueError(f"short tensor read: {tensor.name!r}")
            yield chunk
            remaining -= size


def diff_tensor_bytes(reference: TensorRef, candidate: TensorRef,
                      chunk_bytes=CHUNK_BYTES, budget=None) -> DiffResult:
    """Exact raw comparison, with a separate, non-diagnostic low-byte indicator."""
    if reference.dtype != candidate.dtype or reference.shape != candidate.shape:
        return DiffResult(True, False, [], False, "dtype/shape mismatch")
    if reference.nbytes != candidate.nbytes:
        return DiffResult(False, False, [], False, "byte length mismatch")
    width = candidate.itemsize or 1
    size = max(width, chunk_bytes // width * width)
    accumulator = _DiffAccumulator(candidate)
    for a, b in zip(read_chunks(reference, size, budget), read_chunks(candidate, size, budget)):
        accumulator.update(a, b)
    return accumulator.finish()


# --- per-tensor orchestration ---------------------------------------------------------

@dataclass
class TensorReport:
    tensor: TensorRef
    magic_hits: list = field(default_factory=list)
    bit_depth: Optional[BitDepthResult] = None
    histogram: Optional[HistogramResult] = None
    diff: Optional[DiffResult] = None
    sha256: str = ""
    bytes_scanned: int = 0
    streams_checked: list = field(default_factory=list)
    skipped_checks: list = field(default_factory=list)
    findings_truncated: bool = False

    @property
    def suspicious(self) -> bool:
        return (
            bool(self.magic_hits)
            or (self.histogram is not None and self.histogram.suspicious)
            or (self.diff is not None and self.diff.suspicious)
        )


def analyze_tensor(tensor: TensorRef, verbose_curve: bool = False,
                   reference: Optional[TensorRef] = None, *, chunk_bytes=CHUNK_BYTES,
                   budget=None, experimental_histogram=False) -> TensorReport:
    report = TensorReport(tensor=tensor)
    width = tensor.itemsize or 1
    size = max(width, chunk_bytes // width * width)
    tails, positions, hit_counts, seen = {}, {}, {}, set()
    histogram = np.zeros(256, dtype=np.int64)
    sample = bytearray()
    digest = hashlib.sha256()
    modes = [("raw bytes", 0)]
    if tensor.itemsize and width > 1:
        modes.append(("low byte of each element", 1))
    if tensor.dtype in FLOAT_LAYOUTS and width > 2:
        modes.append(("low two bytes of each element", 2))
    report.streams_checked = [label for label, _ in modes]
    if not tensor.itemsize:
        report.skipped_checks.append("packed storage: element reconstructions and byte planes unsupported")
    report.skipped_checks.append("container metadata and GGUF non-tensor ranges are not signature-scanned")

    def inspect(label, data, lanes):
        tail = tails.get(label, b"")
        position = positions.get(label, 0)
        combined = tail + data
        base = position - len(tail)
        for hit in iter_magic_hits(combined, None, ""):
            logical = base + hit.offset
            key = (label, hit.label, logical)
            if key in seen:
                continue
            group = (label, hit.label)
            if hit_counts.get(group, 0) >= 100:
                report.findings_truncated = True
                continue
            seen.add(key)
            hit_counts[group] = hit_counts.get(group, 0) + 1
            hit.stream, hit.offset = label, logical
            hit.file_offset = tensor.offset + (logical if lanes == 0 else logical // lanes * width + logical % lanes)
            report.magic_hits.append(hit)
        tails[label] = combined[-512:]
        positions[label] = position + len(data)

    accumulator = None
    ref_chunks = None
    if reference is not None:
        if reference.dtype != tensor.dtype or reference.shape != tensor.shape:
            report.diff = DiffResult(True, False, [], False, "dtype/shape mismatch")
        elif reference.nbytes != tensor.nbytes:
            report.diff = DiffResult(False, False, [], False, "byte length mismatch")
        else:
            accumulator = _DiffAccumulator(tensor)
            ref_chunks = read_chunks(reference, size, budget)
    with contextlib.ExitStack() as stack:
        if ref_chunks is not None:
            stack.callback(ref_chunks.close)
        for raw in read_chunks(tensor, size, budget):
            if accumulator is not None:
                accumulator.update(next(ref_chunks), raw)
            digest.update(raw)
            report.bytes_scanned += len(raw)
            if verbose_curve and len(sample) < 65536 * width:
                sample.extend(raw[:65536 * width - len(sample)])
            if tensor.dtype in ("I8", "U8"):
                histogram += np.bincount(np.frombuffer(raw, dtype=np.uint8), minlength=256)
            for label, lanes in modes:
                data = raw if lanes == 0 else np.frombuffer(raw, dtype=np.uint8).reshape(-1, width)[:, :lanes].tobytes()
                inspect(label, data, lanes)
    report.sha256 = digest.hexdigest()
    if tensor.dtype in ("I8", "U8") and report.bytes_scanned:
        p = histogram[histogram > 0] / report.bytes_scanned
        entropy = float(-(p * np.log2(p)).sum())
        report.histogram = HistogramResult(entropy, entropy / 8,
            experimental_histogram and report.bytes_scanned >= 1024 and entropy / 8 >= QUANTIZED_UNIFORMITY_ENTROPY_RATIO,
            "Experimental, uncalibrated byte histogram; legitimate packed or lookup data may be uniform.")
    if verbose_curve:
        report.bit_depth = bit_depth_curve(tensor, bytes(sample))
    if accumulator is not None:
        report.diff = accumulator.finish()
    return report

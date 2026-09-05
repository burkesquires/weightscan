"""The actual statistical tests.

Three detectors, in decreasing order of how much they can be trusted -- read this
docstring before the code, because the order matters and one of them (bit-depth
analysis) exists mostly as a documented negative result.

1. `scan_magic_bytes` -- reconstruct the byte stream formed by the raw tensor bytes
   (and, separately, by just the lowest byte of every element, which is how
   whole-byte LSB-substitution schemes like EvilModel store a payload) and search it
   for known file-format magic numbers. Cheap, essentially zero false positives on
   real weights. Trivially defeated by an attacker who encrypts the payload or
   embeds sub-byte-aligned -- it only catches undisguised payloads.

2. `int_histogram_anomaly` -- for quantized integer tensors (int8/uint8), a real
   quantized weight matrix has a peaked, roughly bell-shaped value histogram
   (quantization maps a small-magnitude, zero-centered float distribution onto the
   integer range). A substituted payload's bytes look close to uniformly
   distributed across 0-255. This is a legitimate, well-founded signal *for
   quantized formats specifically*, because "peaked vs. uniform" is a real,
   checkable difference in expected distribution shape.

3. `bit_depth_curve` -- DOES NOT WORK the way an earlier version of this file
   assumed, and it's kept specifically to document that, with numbers. The
   original hypothesis was: real trained weights carry genuine information in
   most of their mantissa, so only the lowest few bits are noise, and an
   attacker overwriting more bits than that should be visible as anomalously
   "random-looking" bits extending too deep. Empirically (see tests/, and the
   README), this is false for unquantized float32/float16 weights: representing
   any continuously-varying real number in IEEE-754 binary makes essentially the
   entire mantissa look statistically uniform, regardless of whether that number
   came from a training run or from a random number generator. A clean tensor
   and one with its lowest two bytes per element replaced by random data produce
   near-identical entropy curves through at least 20 of a float32's 23 mantissa
   bits. There is no usable "noise floor" to compare against without a reference
   file. This function now returns the curve as descriptive information only --
   it never sets `suspicious`, and the CLI shows it only under --verbose.

The one detector that actually gets at this reliably, `diff_against_reference`
below, requires something the other three don't: a copy of the file you trust.
That's not a limitation specific to this tool -- it's the actual state of the
art here. See the README.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .formats import FLOAT_LAYOUTS, ITEMSIZE, TensorRef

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

# Signatures 2-3 bytes long collide with chance byte patterns constantly in a
# multi-hundred-KB-per-tensor haystack (verified empirically against the clean test
# fixture -- GZIP's 2-byte magic alone produced several hits per tensor in plain
# Gaussian noise). Anything that short needs a secondary structural check before
# being reported, or every scan is dominated by noise.
_MZ_CONFIRM = b"This program cannot be run in DOS mode"


def _confirm_gzip(window: bytes) -> bool:
    # RFC 1952: byte 2 = compression method (8 = deflate, the only value in
    # practice), byte 3 = flags, top 3 bits of which are reserved-must-be-zero.
    return len(window) >= 4 and window[2] == 0x08 and (window[3] & 0xE0) == 0


_BZ2_PI_MAGIC = b"\x31\x41\x59\x26\x53\x59"


def _confirm_bzh(window: bytes) -> bool:
    # bzip2: "BZh" + a digit '1'-'9' (block size in units of 100KB) + the fixed
    # 6-byte "pi" magic (0x314159265359) that starts every compressed block --
    # part of the format, present in every real .bz2 file. A block-size digit
    # alone (1/256 * 9/256 chance) is not tight enough at gigabyte-tensor scale
    # (verified empirically -- see README); requiring the full 10-byte signature
    # brings the chance collision rate to effectively zero.
    return len(window) >= 10 and 0x31 <= window[3] <= 0x39 and window[4:10] == _BZ2_PI_MAGIC


def _confirm_generic_structured(window: bytes) -> bool:
    # Real file-format headers immediately following a magic number are small
    # integers (version numbers, lengths, flags) -- which, unlike IID random bytes,
    # tend to contain repeated or zero bytes. Requiring >=2 zero bytes among the 8
    # bytes right after the match cuts the false-positive rate on random tensor
    # data by roughly 3-4 orders of magnitude (P(>=2 zero in 8 uniform random bytes)
    # ~ 2e-4) at the cost of very rarely missing a real payload whose header happens
    # to avoid zero bytes entirely -- an acceptable trade for a magic-byte scan that
    # otherwise fires on any multi-hundred-MB tensor by chance alone (verified: see
    # tests/test_detection.py and the /tmp scale check in the README).
    if len(window) < 8:
        return False
    return window.count(0x00) >= 2


# Signatures without a format-specific confirmation function above fall back to the
# generic structural check for anything <=4 bytes (longer signatures are already
# rare enough by chance -- see README for the actual base-rate numbers).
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


def _find_all(haystack: bytes, needle: bytes, limit: int = 5):
    start = 0
    found = []
    while len(found) < limit:
        idx = haystack.find(needle, start)
        if idx == -1:
            break
        found.append(idx)
        start = idx + 1
    return found


def scan_magic_bytes(raw: bytes, low_byte_stream: Optional[bytes], stream_label_low: str) -> list:
    hits = []
    streams = [("raw bytes", raw)]
    if low_byte_stream is not None:
        streams.append((stream_label_low, low_byte_stream))

    for stream_name, data in streams:
        for label, sigs in MAGIC_SIGNATURES.items():
            for sig in sigs:
                for idx in _find_all(data, sig):
                    if sig == b"MZ":
                        window = data[idx: idx + 512]
                        if _MZ_CONFIRM not in window:
                            continue
                    elif sig in _SHORT_SIGNATURE_CONFIRM:
                        window = data[idx: idx + 12]
                        if not _SHORT_SIGNATURE_CONFIRM[sig](window):
                            continue
                    elif len(sig) <= _GENERIC_CONFIRM_MAX_LEN:
                        window = data[idx + len(sig): idx + len(sig) + 8]
                        if not _confirm_generic_structured(window):
                            continue
                    hits.append(MagicHit(label=label, stream=stream_name, offset=idx))
    return hits


# --- quantized-integer histogram shape --------------------------------------------

# A real quantized weight tensor's value histogram should be *substantially* less
# random-looking than uniform. This threshold is conservative on purpose: it's the
# fraction of theoretical max entropy (8 bits for a byte) above which we say "this
# looks too flat to be a real quantized parameter distribution." Genuine int8
# quantized layers we've spot-checked land well under this; degenerate cases
# (a tensor that's legitimately supposed to be ~uniform, e.g. certain embedding or
# lookup structures) are the known false-positive risk -- see README.
QUANTIZED_UNIFORMITY_ENTROPY_RATIO = 0.97


@dataclass
class HistogramResult:
    entropy_bits: float
    entropy_ratio: float   # entropy_bits / 8
    suspicious: bool
    reason: str


def int_histogram_anomaly(tensor: TensorRef, raw: bytes) -> Optional[HistogramResult]:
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
    suspicious = ratio >= QUANTIZED_UNIFORMITY_ENTROPY_RATIO
    reason = ""
    if suspicious:
        reason = (
            f"value histogram entropy is {entropy:.2f}/8 bits ({ratio:.1%} of max) -- "
            f"close to uniformly distributed across all 256 byte values. A genuine "
            f"quantized weight tensor is expected to be peaked around its zero-point, "
            f"not flat; this looks more like substituted or encrypted data than "
            f"quantized parameters. Can be a false positive for tensors that are "
            f"legitimately near-uniform by design (some embedding/hash structures) -- "
            f"check what the tensor actually is before concluding anything."
        )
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
    counts = np.bincount(values, minlength=1 << k).astype(np.float64)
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
    arr = np.frombuffer(raw[:usable], dtype=int_dtype)

    curve = []
    for k in CANDIDATE_K:
        if k > mantissa_bits:
            break
        low_k = (arr & ((1 << k) - 1)).astype(np.int64)
        if low_k.size > 4_000_000:
            rng = np.random.default_rng(0)
            low_k = rng.choice(low_k, size=4_000_000, replace=False)
        ent = _shannon_entropy_of_values(low_k, k)
        curve.append(BitDepthPoint(k=k, entropy_bits=ent, entropy_ratio=ent / k if k else 1.0))

    return BitDepthResult(dtype=tensor.dtype, mantissa_bits=mantissa_bits, curve=curve)


# --- reference diff: the detector that actually works for this attack ---------------

@dataclass
class DiffResult:
    shape_or_dtype_mismatch: bool
    identical: bool
    byte_column_diff_fraction: list   # index i = fraction of elements differing in byte i (0=LSB)
    suspicious: bool
    reason: str


def diff_tensor_bytes(reference: TensorRef, candidate: TensorRef) -> DiffResult:
    """Compare a tensor against a trusted reference copy of the same checkpoint.

    The signature of low-byte payload substitution (EvilModel-style) is specific
    and hard to produce innocently: the low byte-plane(s) differ in nearly every
    element, while the high byte-plane(s) -- sign and exponent, which determine
    the value's actual magnitude -- are untouched. A legitimately different
    checkpoint (retrained, fine-tuned, re-quantized) changes the *value*, which
    generally moves the exponent too; it doesn't leave the top bytes bit-for-bit
    identical across nearly the whole tensor while rewriting only the bottom ones.
    """
    if reference.dtype != candidate.dtype or reference.shape != candidate.shape:
        return DiffResult(True, False, [], False, "dtype/shape mismatch -- can't byte-diff")

    itemsize = ITEMSIZE.get(reference.dtype)
    if not itemsize:
        return DiffResult(False, False, [], False, f"unsupported dtype {reference.dtype} for byte-diff")

    a = reference.read()
    b = candidate.read()
    if a == b:
        return DiffResult(False, True, [0.0] * itemsize, False, "byte-identical")

    n = min(len(a), len(b)) // itemsize * itemsize
    int_dtype = {1: np.uint8, 2: np.uint16, 4: np.uint32, 8: np.uint64}[itemsize]
    arr_a = np.frombuffer(a[:n], dtype=int_dtype)
    arr_b = np.frombuffer(b[:n], dtype=int_dtype)

    fractions = []
    for byte_i in range(itemsize):
        shift = byte_i * 8
        ba = (arr_a >> shift) & 0xFF
        bb = (arr_b >> shift) & 0xFF
        fractions.append(float(np.mean(ba != bb)))

    # Suspicious pattern: the low byte(s) differ almost everywhere, but the highest
    # byte (sign+exponent for float formats) is essentially untouched.
    low_changed = fractions[0] > 0.5
    high_untouched = fractions[-1] < 0.01
    suspicious = low_changed and high_untouched and itemsize > 1
    reason = ""
    if suspicious:
        reason = (
            f"low byte differs in {fractions[0]:.1%} of elements while the "
            f"highest byte (sign/exponent) differs in only {fractions[-1]:.1%} -- "
            f"consistent with magnitude-preserving low-byte substitution, not a "
            f"genuinely different set of trained values."
        )
    return DiffResult(False, False, fractions, suspicious, reason)


# --- per-tensor orchestration ---------------------------------------------------------

@dataclass
class TensorReport:
    tensor: TensorRef
    magic_hits: list = field(default_factory=list)
    bit_depth: Optional[BitDepthResult] = None
    histogram: Optional[HistogramResult] = None
    diff: Optional[DiffResult] = None

    @property
    def suspicious(self) -> bool:
        return (
            bool(self.magic_hits)
            or (self.histogram is not None and self.histogram.suspicious)
            or (self.diff is not None and self.diff.suspicious)
        )


def analyze_tensor(tensor: TensorRef, verbose_curve: bool = False,
                    reference: Optional[TensorRef] = None) -> TensorReport:
    raw = tensor.read()
    low_byte_stream = None
    itemsize = ITEMSIZE.get(tensor.dtype)
    if itemsize and itemsize >= 1 and len(raw) >= itemsize:
        arr = np.frombuffer(raw[: (len(raw) // itemsize) * itemsize],
                             dtype={1: np.uint8, 2: np.uint16, 4: np.uint32, 8: np.uint64}[itemsize])
        low_byte_stream = (arr & 0xFF).astype(np.uint8).tobytes()

    hits = scan_magic_bytes(raw, low_byte_stream, "low byte of each element")
    hist = int_histogram_anomaly(tensor, raw)
    bd = bit_depth_curve(tensor, raw) if verbose_curve else None
    diff = diff_tensor_bytes(reference, tensor) if reference is not None else None
    return TensorReport(tensor=tensor, magic_hits=hits, bit_depth=bd, histogram=hist, diff=diff)

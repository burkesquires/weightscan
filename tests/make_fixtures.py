"""Builds three synthetic safetensors files for testing:

- clean.safetensors: ordinary small-Gaussian weights, the way a trained model
  actually looks.
- poisoned.safetensors: identical, except one tensor has had its two lowest bytes
  per float32 element overwritten -- the low byte carries a fake ELF header
  followed by random bytes (an EvilModel-style whole-byte LSB substitution), and
  the second-lowest byte is also randomized to push the payload capacity up. The
  top two bytes (sign + exponent) are left untouched, so the tensor's apparent
  *magnitude* distribution barely changes -- exactly the "steal precision you're
  not using" trick the real technique relies on.

This isn't malware -- the "payload" is just an ELF magic number followed by
seeded pseudorandom filler, enough to trip both detectors without being anything that runs.
"""
from __future__ import annotations

import json
import tempfile
import struct
from pathlib import Path

import numpy as np

_TEMP_DIRS = []

_DTYPE_TO_ST = {
    np.dtype("float32"): "F32",
    np.dtype("float16"): "F16",
    np.dtype("int8"): "I8",
    np.dtype("uint8"): "U8",
}


def write_safetensors(path: Path, tensors: dict) -> None:
    header = {}
    blobs = []
    offset = 0
    for name, arr in tensors.items():
        arr = np.ascontiguousarray(arr)
        b = arr.tobytes()
        header[name] = {
            "dtype": _DTYPE_TO_ST[arr.dtype],
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(b)],
        }
        offset += len(b)
        blobs.append(b)
    header_json = json.dumps(header).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(header_json)))
        f.write(header_json)
        for b in blobs:
            f.write(b)


def make_clean_tensors(seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    # A realistic int8 quantized tensor is peaked around its zero-point, not
    # uniform across -128..127 -- round a small-scale Gaussian and clip.
    quant = np.clip(np.round(rng.standard_normal((64, 32)) * 25), -127, 127).astype(np.int8)
    return {
        "layer1.weight": (rng.standard_normal((512, 256)) * 0.02).astype(np.float32),
        "layer1.bias": (rng.standard_normal((512,)) * 0.01).astype(np.float32),
        "layer2.weight": (rng.standard_normal((256, 512)) * 0.02).astype(np.float16),
        "layer2.bias": (rng.standard_normal((256,)) * 0.01).astype(np.float16),
        "embed.weight": quant,
    }


def poison(tensors: dict, target: str = "layer1.weight", seed: int = 1, include_header: bool = True) -> dict:
    out = dict(tensors)
    arr = out[target]
    assert arr.dtype == np.float32
    numel = arr.size
    view = arr.copy().view(np.uint8).reshape(numel, 4)  # [:,0]=LSB .. [:,3]=MSB (little-endian)

    rng = np.random.default_rng(seed)
    payload_low = bytearray(rng.integers(0, 256, size=numel, dtype=np.uint8).tobytes())
    # A real ELF header is magic + EI_CLASS + EI_DATA + EI_VERSION + EI_OSABI +
    # EI_ABIVERSION + 7 bytes of zero padding -- include that structure (not just
    # the bare magic) so this fixture matches what an actual embedded executable
    # looks like, rather than magic-bytes-floating-in-noise.
    fake_elf_header = b"\x7fELF" + bytes([2, 1, 1, 0, 0]) + b"\x00" * 7
    if include_header:
        payload_low[: len(fake_elf_header)] = fake_elf_header
    payload_second = rng.integers(0, 256, size=numel, dtype=np.uint8)

    view[:, 0] = np.frombuffer(bytes(payload_low), dtype=np.uint8)
    view[:, 1] = payload_second
    # columns 2,3 (exponent + sign) untouched -> magnitude roughly preserved

    out[target] = view.view(np.float32).reshape(arr.shape)
    return out


def poison_quantized(tensors: dict, target: str = "embed.weight", seed: int = 2) -> dict:
    """Simulate a substituted quantized tensor: replace it with uniform random
    bytes of the same shape/dtype -- no peaked distribution, as a payload would
    look once base64/compression/encryption has flattened its byte statistics."""
    out = dict(tensors)
    arr = out[target]
    rng = np.random.default_rng(seed)
    out[target] = rng.integers(-128, 128, size=arr.shape, dtype=np.int8)
    return out


def build(directory=None, include_header=True) -> tuple:
    if directory is None:
        temp = tempfile.TemporaryDirectory(prefix="weightscan-fixtures-")
        _TEMP_DIRS.append(temp)
        directory = Path(temp.name)
    directory = Path(directory)
    clean = make_clean_tensors()
    poisoned = poison(clean, include_header=include_header)
    poisoned_quant = poison_quantized(clean)
    clean_path = directory / "clean.safetensors"
    poisoned_path = directory / "poisoned.safetensors"
    poisoned_quant_path = directory / "poisoned_quant.safetensors"
    write_safetensors(clean_path, clean)
    write_safetensors(poisoned_path, poisoned)
    write_safetensors(poisoned_quant_path, poisoned_quant)
    return clean_path, poisoned_path, poisoned_quant_path


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Write harmless reproducible detection fixtures")
    parser.add_argument("directory", type=Path, help="output directory")
    args = parser.parse_args()
    c, p, pq = build(args.directory)
    print(f"wrote {c}")
    print(f"wrote {p}")
    print(f"wrote {pq}")

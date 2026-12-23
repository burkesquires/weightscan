"""Reproducible sparse, zero-filled tensor benchmark; each case is a fresh process.

Run: python tools/benchmark.py --mib 64 256 --chunk-mib 8
RSS includes Python/NumPy and is platform dependent. Zero-filled data is a scale
control, not representative weights or a detection accuracy benchmark.
"""
import argparse
import json
from pathlib import Path
import platform
import resource
import struct
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from weightscan.cli import _scan_file


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mib", nargs="+", type=int, default=[64, 256])
    parser.add_argument("--chunk-mib", type=int, default=8)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--different", action="store_true", help="change every lowest float byte to exercise difference accumulation")
    args = parser.parse_args()
    if min(args.mib) <= 0 or args.chunk_mib <= 0:
        parser.error("sizes must be positive")
    if not args.worker:
        for size in args.mib:
            subprocess.run([sys.executable, "-B", __file__, "--worker", "--mib", str(size),
                            "--chunk-mib", str(args.chunk_mib)] + (["--different"] if args.different else []), check=True)
        return
    size = args.mib[0] * 1024 * 1024
    with tempfile.TemporaryDirectory(prefix="weightscan-benchmark-") as directory:
        path = Path(directory) / "zeros.safetensors"
        header = json.dumps({"control": {"dtype": "F32", "shape": [size // 4],
                                      "data_offsets": [0, size]}}).encode()
        with path.open("wb") as f:
            f.write(struct.pack("<Q", len(header)) + header)
            f.truncate(8 + len(header) + size)
        candidate = path
        if args.different:
            candidate = Path(directory) / "changed.safetensors"
            block = b"\1\0\0\0" * (min(size, args.chunk_mib * 1024 * 1024) // 4)
            with candidate.open("wb") as f:
                f.write(struct.pack("<Q", len(header)) + header)
                for _ in range(size // len(block)):
                    f.write(block)
                f.write(block[:size % len(block)])
            del block
        started = time.monotonic()
        result = _scan_file(candidate, reference_path=path, chunk_bytes=args.chunk_mib * 1024 * 1024)
        elapsed = time.monotonic() - started
        assert result["analysis_status"] == "complete" and result["integrity_status"] == ("different" if args.different else "identical")
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        rss_bytes = rss if sys.platform == "darwin" else rss * 1024
        print(json.dumps({"tensor_mib": args.mib[0], "chunk_mib": args.chunk_mib,
                          "seconds": round(elapsed, 3), "peak_rss_mib": round(rss_bytes / 1024**2, 2),
                          "python": platform.python_version(), "platform": platform.platform(),
                          "integrity_status": result["integrity_status"]}))


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .analysis import analyze_tensor
from .formats import sniff_and_iter


def _index_by_name(path: Path) -> dict:
    return {t.name: t for t in sniff_and_iter(path)}


def _scan_file(path: Path, verbose: bool, reference_path: Path = None) -> dict:
    tensors = list(sniff_and_iter(path))
    ref_index = _index_by_name(reference_path) if reference_path else {}
    reports = []
    for t in tensors:
        ref = ref_index.get(t.name)
        rep = analyze_tensor(t, verbose_curve=verbose, reference=ref)
        reports.append(rep)

    missing_from_ref = [t.name for t in tensors if reference_path and t.name not in ref_index]
    suspicious = [r for r in reports if r.suspicious]
    return {
        "file": str(path),
        "reference": str(reference_path) if reference_path else None,
        "tensor_count": len(tensors),
        "suspicious_count": len(suspicious),
        "missing_from_reference": missing_from_ref,
        "reports": reports,
    }


def _print_human(result: dict, verbose: bool) -> None:
    path = result["file"]
    n = result["tensor_count"]
    suspicious = [r for r in result["reports"] if r.suspicious]
    print(f"\n{path}")
    print(f"  {n} tensors scanned" + (f", compared against {result['reference']}" if result["reference"] else ""))
    if result["missing_from_reference"]:
        print(f"  note: {len(result['missing_from_reference'])} tensor(s) not present in reference "
              f"(new/renamed, not itself suspicious): {result['missing_from_reference'][:5]}"
              + (" ..." if len(result["missing_from_reference"]) > 5 else ""))

    if not suspicious:
        print("  no magic-byte hits, no quantized-histogram anomalies"
              + (", no reference-diff anomalies" if result["reference"] else ""))
    for r in suspicious:
        print(f"  [!] {r.tensor.name}  ({r.tensor.dtype}, shape={r.tensor.shape})")
        for hit in r.magic_hits:
            print(f"        magic-byte hit: {hit.label} in {hit.stream} at offset {hit.offset}")
        if r.histogram and r.histogram.suspicious:
            print(f"        histogram anomaly: {r.histogram.reason}")
        if r.diff and r.diff.suspicious:
            print(f"        reference-diff anomaly: {r.diff.reason}")

    if verbose:
        print("  -- descriptive bit-depth curves (NOT a verdict -- see README) --")
        for r in result["reports"]:
            if r.bit_depth is None:
                continue
            curve_str = ", ".join(f"k={p.k}:{p.entropy_ratio:.3f}" for p in r.bit_depth.curve)
            print(f"    {r.tensor.name} [{r.bit_depth.dtype}]: {curve_str}")

    if suspicious:
        print(f"\n  SUSPICIOUS: {len(suspicious)}/{n} tensors flagged in {path}")
    else:
        print(f"\n  clean: no anomalies found in {path} (see README for what this does and doesn't rule out)")


def _to_jsonable(result: dict) -> dict:
    out = {
        "file": result["file"], "reference": result["reference"],
        "tensor_count": result["tensor_count"], "suspicious_count": result["suspicious_count"],
        "missing_from_reference": result["missing_from_reference"], "tensors": [],
    }
    for r in result["reports"]:
        entry = {
            "name": r.tensor.name, "dtype": r.tensor.dtype, "shape": list(r.tensor.shape),
            "suspicious": r.suspicious,
            "magic_hits": [{"label": h.label, "stream": h.stream, "offset": h.offset} for h in r.magic_hits],
        }
        if r.histogram is not None:
            entry["histogram"] = {
                "entropy_ratio": r.histogram.entropy_ratio,
                "suspicious": r.histogram.suspicious, "reason": r.histogram.reason,
            }
        if r.diff is not None:
            entry["reference_diff"] = {
                "byte_column_diff_fraction": r.diff.byte_column_diff_fraction,
                "suspicious": r.diff.suspicious, "reason": r.diff.reason,
                "identical": r.diff.identical,
            }
        if r.bit_depth is not None:
            entry["bit_depth_curve_descriptive_only"] = [
                {"k": p.k, "entropy_ratio": p.entropy_ratio} for p in r.bit_depth.curve
            ]
        out["tensors"].append(entry)
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="weightscan",
        description="Checks for known ways to hide a payload in a safetensors/GGUF weight "
                     "file: undisguised magic-byte signatures, implausibly-flat quantized "
                     "value histograms, and (with --reference) magnitude-preserving low-byte "
                     "substitution against a trusted copy. Does not handle pickle-based "
                     ".bin/.pt/.ckpt -- use picklescan/modelscan for those. Read the README's "
                     "limitations section before trusting a clean result.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    scan_p = sub.add_parser("scan", help="scan one or more model files")
    scan_p.add_argument("paths", nargs="+", help="safetensors/GGUF file(s) to scan")
    scan_p.add_argument("--reference", type=Path, default=None,
                         help="a trusted copy of the same checkpoint to diff every file against "
                              "(by far the strongest check this tool has -- see README)")
    scan_p.add_argument("--json", action="store_true", help="emit JSON instead of human-readable text")
    scan_p.add_argument("--verbose", action="store_true",
                         help="also print the descriptive (non-verdict) bit-depth curve per tensor")

    diff_p = sub.add_parser("diff", help="compare two model files tensor-by-tensor")
    diff_p.add_argument("reference", type=Path, help="trusted/known-good file")
    diff_p.add_argument("candidate", type=Path, help="file to check against the reference")
    diff_p.add_argument("--json", action="store_true")

    args = parser.parse_args(argv)

    if args.command == "diff":
        result = _scan_file(args.candidate, verbose=False, reference_path=args.reference)
        if args.json:
            print(json.dumps(_to_jsonable(result), indent=2))
        else:
            _print_human(result, verbose=False)
        return 1 if result["suspicious_count"] > 0 else 0

    # scan
    any_suspicious = False
    all_results = []
    for p in args.paths:
        path = Path(p)
        try:
            result = _scan_file(path, verbose=args.verbose, reference_path=args.reference)
        except Exception as e:
            print(f"{path}: ERROR: {e}", file=sys.stderr)
            any_suspicious = True
            continue
        all_results.append(result)
        if result["suspicious_count"] > 0:
            any_suspicious = True
        if not args.json:
            _print_human(result, args.verbose)

    if args.json:
        print(json.dumps([_to_jsonable(r) for r in all_results], indent=2))

    return 1 if any_suspicious else 0


if __name__ == "__main__":
    sys.exit(main())

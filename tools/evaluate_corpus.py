"""Validate pre-downloaded pinned corpus controls offline; never loads models."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from weightscan.cli import _scan_file
from weightscan.inventory import read_json, resolve_member


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--manifest", type=Path, default=Path(__file__).resolve().parent.parent / "docs/corpus.json")
    args = parser.parse_args()
    for entry in read_json(args.manifest)["artifacts"]:
        path = resolve_member(args.root, entry["path"])
        result = _scan_file(path, reference_path=path, expected_sha256=entry["sha256"])
        assert result["expected_hash_matches"], f"hash mismatch: {entry['path']}"
        assert result["analysis_status"] == "complete", result["errors"]
        assert result["integrity_status"] == "identical"
        assert result["tensor_count"] == entry["expected_tensors"]
        assert result["comparison_coverage"]["matched"] == entry["expected_tensors"]
        print(json.dumps({"file": entry["path"], "tensor_count": result["tensor_count"],
                          "sha256": result["sha256"], "suspicious_count": result["suspicious_count"],
                          "analysis_status": result["analysis_status"], "integrity_status": result["integrity_status"]}))


if __name__ == "__main__":
    main()

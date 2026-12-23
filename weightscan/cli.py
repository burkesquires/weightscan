"""Versioned offline scan reports and strict integrity policy."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

from . import __version__
from .analysis import ScanBudget, analyze_tensor, hash_file as _hash_file, stat_identity as _stat_identity
from .formats import CHUNK_BYTES, MAX_HEADER_BYTES, ResourceLimit, UnsupportedFormat, parse_file

SCHEMA_VERSION = "1.0"
DETECTORS = {"signature": "2", "exact-reference": "2", "integer-histogram-experimental": "2"}


def _base_result(path, reference_path=None):
    return {"schema_version": SCHEMA_VERSION, "tool_version": __version__, "file": str(path),
            "reference": str(reference_path) if reference_path else None,
            "format": None, "structural_status": "unknown", "analysis_status": "failed",
            "integrity_status": "incomplete" if reference_path else "no_reference",
            "sha256": None, "reference_sha256": None, "tensor_count": 0,
            "tensors_scanned": 0, "tensor_bytes_scanned": 0, "processing_bytes_read": 0,
            "suspicious_count": 0, "missing_from_reference": [], "missing_from_candidate": [],
            "metadata_matches_reference": None, "non_tensor_ranges": [],
            "detectors": DETECTORS, "errors": [], "reports": [], "policy_violation": False,
            "comparison_coverage": {"matched": 0, "candidate": 0, "reference": 0}}


def _scan_file(path: Path, verbose=False, reference_path=None, *, chunk_bytes=CHUNK_BYTES,
               max_header_bytes=MAX_HEADER_BYTES, max_bytes=None, max_seconds=None,
               experimental_histogram=False, integrity_policy="artifact", exploratory=False,
               expected_sha256=None) -> dict:
    path = Path(path)
    reference_path = Path(reference_path) if reference_path else None
    result = _base_result(path, reference_path)
    result["experimental_histogram_enabled"] = experimental_histogram
    if expected_sha256:
        result["expected_sha256"] = expected_sha256.lower()
        result["expected_hash_matches"] = None
        result["integrity_status"] = "incomplete"
    budget = ScanBudget(max_bytes, max_seconds)
    phase = "candidate"
    try:
        budget.consume()
        before = _stat_identity(path)
        parsed = parse_file(path, max_header_bytes)
        budget.consume()
        result.update(format=parsed.format, structural_status="valid", tensor_count=len(parsed.tensors),
                      non_tensor_ranges=[{"offset": a, "nbytes": b} for a, b in parsed.non_tensor_ranges])
        result["sha256"] = _hash_file(path, chunk_bytes, budget)
        ref_index = {}
        ref_before = None
        if reference_path:
            phase = "reference"
            ref_before = _stat_identity(reference_path)
            ref = parse_file(reference_path, max_header_bytes)
            result["reference_sha256"] = _hash_file(reference_path, chunk_bytes, budget)
            ref_index = {t.name: t for t in ref.tensors}
            names = {t.name for t in parsed.tensors}
            result["missing_from_reference"] = sorted(names - ref_index.keys())
            result["missing_from_candidate"] = sorted(ref_index.keys() - names)
            result["metadata_matches_reference"] = parsed.metadata == ref.metadata
            result["comparison_coverage"] = {"matched": 0, "candidate": len(names), "reference": len(ref_index)}
        phase = "analysis"
        for tensor in parsed.tensors:
            report = analyze_tensor(tensor, verbose_curve=verbose, reference=ref_index.get(tensor.name),
                                    chunk_bytes=chunk_bytes, budget=budget,
                                    experimental_histogram=experimental_histogram)
            result["reports"].append(report)
            if report.diff is not None:
                result["comparison_coverage"]["matched"] += 1
        if _stat_identity(path) != before or (reference_path and _stat_identity(reference_path) != ref_before):
            raise ValueError("file changed during scan; rerun against an immutable snapshot")
        result["analysis_status"] = "complete"
        if any(r.findings_truncated for r in result["reports"]):
            raise ResourceLimit("confirmed finding limit exhausted; report is truncated")
        if reference_path:
            tensors_identical = (not result["missing_from_reference"] and not result["missing_from_candidate"]
                                 and all(r.diff and r.diff.identical for r in result["reports"]))
            same = (result["sha256"] == result["reference_sha256"] if integrity_policy == "artifact"
                    else tensors_identical)
            result["reference_matches"] = same
            result["integrity_status"] = "identical" if same else "different"
        if expected_sha256:
            result["expected_hash_matches"] = result["sha256"] == expected_sha256.lower()
            if not result["expected_hash_matches"]:
                result["integrity_status"] = "different"
                result["policy_violation"] = True
            elif not reference_path:
                result["integrity_status"] = "identical"
    except (OSError, ValueError, TypeError, KeyError, OverflowError, RecursionError) as exc:
        status = "resource_limit" if isinstance(exc, ResourceLimit) else "unsupported" if isinstance(exc, UnsupportedFormat) else "error"
        if phase == "candidate" and result["structural_status"] == "unknown":
            result["structural_status"] = "unsupported" if status == "unsupported" else "unknown" if isinstance(exc, (OSError, ResourceLimit)) else "invalid"
        result["analysis_status"] = "partial" if result["structural_status"] == "valid" else "failed"
        if reference_path or expected_sha256:
            result["integrity_status"] = "incomplete"
        result["errors"].append({"code": status, "phase": phase, "message": str(exc) or type(exc).__name__})
    result["processing_bytes_read"] = budget.bytes_read
    result["tensors_scanned"] = len(result["reports"])
    result["tensor_bytes_scanned"] = sum(r.bytes_scanned for r in result["reports"])
    result["suspicious_count"] = sum(bool(r.suspicious) for r in result["reports"])
    result["policy_violation"] = (result["policy_violation"] or result["suspicious_count"] > 0 or
                                  (not exploratory and result["integrity_status"] == "different"))
    result["integrity_policy"] = integrity_policy
    result["exploratory"] = exploratory
    return result


# These codes describe the evidence for each file. Matching a tensor reference
# can legitimately coexist with a different artifact digest.
_REASON_TEXT = {
    "analysis_failed": "Analysis failed",
    "analysis_partial": "Analysis is incomplete",
    "no_reference": "File integrity is unverified because no reference or expected digest was supplied",
    "reference_hash_match": "File SHA-256 matches the reference",
    "reference_hash_mismatch": "File SHA-256 differs from the reference",
    "tensor_match": "All tensors match under the tensor policy",
    "tensor_mismatch": "Tensors differ under the tensor policy",
    "reference_difference_allowed": "Exploratory mode permits the reference difference",
    "expected_hash_match": "File SHA-256 matches the expected digest",
    "expected_hash_mismatch": "File SHA-256 differs from the expected digest",
    "manifest_match": "File size and SHA-256 match the manifest",
    "manifest_mismatch": "File size or SHA-256 differs from the manifest",
    "indicators_found": "Configured indicators require investigation",
    "no_indicators": "No configured indicators found",
}


def _exit_code(result):
    return 2 if result["analysis_status"] != "complete" else int(result["policy_violation"])


def _decision(result):
    reasons = []
    if result["analysis_status"] != "complete":
        reasons.append("analysis_" + result["analysis_status"])
    else:
        if result["reference"]:
            matched = result["sha256"] is not None and result["sha256"] == result["reference_sha256"]
            reasons.append("reference_hash_match" if matched else "reference_hash_mismatch")
            if result["integrity_policy"] == "tensors":
                reasons.append("tensor_match" if result["reference_matches"] else "tensor_mismatch")
            if result["exploratory"] and not result["reference_matches"]:
                reasons.append("reference_difference_allowed")
        if "manifest_integrity" in result:
            reasons.append("manifest_match" if result["manifest_integrity"] == "identical" else "manifest_mismatch")
        elif "expected_hash_matches" in result:
            reasons.append("expected_hash_match" if result["expected_hash_matches"] else "expected_hash_mismatch")
        elif not result["reference"]:
            reasons.append("no_reference")
        if not result["suspicious_count"] and result["format"] != "safetensors-index":
            reasons.append("no_indicators")
    if result["suspicious_count"]:
        reasons.append("indicators_found")
    return {"exit_code": _exit_code(result), "reasons": reasons}


def _to_jsonable(result):
    out = {k: v for k, v in result.items() if k != "reports"}
    out["decision"] = _decision(result)
    out["tensors"] = []
    for report in result["reports"]:
        t = report.tensor
        entry = {"name": t.name, "dtype": t.dtype, "shape": list(t.shape), "offset": t.offset,
                 "nbytes": t.nbytes, "sha256": report.sha256, "bytes_scanned": report.bytes_scanned,
                 "suspicious": bool(report.suspicious), "magic_hits": [asdict(h) for h in report.magic_hits],
                 "streams_checked": report.streams_checked, "skipped_checks": report.skipped_checks,
                 "findings_truncated": report.findings_truncated}
        if report.histogram:
            entry["histogram"] = asdict(report.histogram)
            entry["histogram"]["finding_id"] = "WS-HISTOGRAM-001" if report.histogram.suspicious else None
        if report.diff:
            entry["reference_diff"] = asdict(report.diff)
            entry["reference_diff"]["finding_id"] = "WS-LOW-BYTE-001" if report.diff.suspicious else None
        if report.bit_depth:
            entry["bit_depth_curve_descriptive_only"] = [asdict(p) for p in report.bit_depth.curve]
        out["tensors"].append(entry)
    return out


def _safe(value):
    return json.dumps(str(value), ensure_ascii=True)


def _print_human(result, verbose=False):
    print(f"{_safe(result['file'])}: structure={result['structural_status']}, "
          f"analysis={result['analysis_status']}, integrity={result['integrity_status']}")
    if result["format"] != "safetensors-index" and result["structural_status"] == "valid":
        print(f"  {result['tensors_scanned']}/{result['tensor_count']} tensors scanned. "
              f"{result['suspicious_count']} tensors with configured indicators.")
    for error in result["errors"]:
        print(f"  ERROR ({error['phase']}): {_safe(error['message'])}")
    for key in ("missing_from_reference", "missing_from_candidate"):
        if result[key]:
            print(f"  {key}: {_safe(result[key])}")
    if result["metadata_matches_reference"] is not None:
        print(f"  metadata matches reference: {result['metadata_matches_reference']}")
    for report in result["reports"]:
        if report.suspicious or (report.diff and not report.diff.identical) or verbose:
            print(f"  {_safe(report.tensor.name)} ({report.tensor.dtype}, {report.tensor.shape})")
            if report.diff:
                print(f"    reference: {report.diff.reason}")
            for hit in report.magic_hits:
                print(f"    {hit.label}: {hit.stream} offset={hit.offset}, file offset={hit.file_offset}")
            if report.histogram and report.histogram.suspicious:
                print(f"    {report.histogram.reason}")
            if verbose and report.bit_depth:
                print("    descriptive entropy: " + ", ".join(f"{p.k}:{p.entropy_ratio:.3f}" for p in report.bit_depth.curve))
    decision = _decision(result)
    summary = ". ".join(_REASON_TEXT[reason] for reason in decision["reasons"])
    print(f"  File result [exit {decision['exit_code']}] {summary}.")


def _inventory_command(args):
    from .inventory import MANIFEST_SCHEMA, discover
    try:
        root, paths, indexes = discover(args.path, args.max_header_bytes)
        records = []
        results = []
        for path in paths:
            result = _scan_file(path, max_header_bytes=args.max_header_bytes,
                                chunk_bytes=args.chunk_bytes, max_bytes=args.max_bytes,
                                max_seconds=args.max_seconds)
            results.append(result)
            record = {"path": path.relative_to(root).as_posix(), "size_bytes": path.stat().st_size,
                      "sha256": result["sha256"], "format": result["format"],
                      "analysis_status": result["analysis_status"], "errors": result["errors"],
                      "tensors": _to_jsonable(result)["tensors"]}
            records.append(record)
        for path in indexes:
            records.append({"path": path.relative_to(root).as_posix(), "size_bytes": path.stat().st_size,
                            "sha256": _hash_file(path, args.chunk_bytes, ScanBudget(args.max_bytes, args.max_seconds)),
                            "format": "safetensors-index", "analysis_status": "complete", "tensors": []})
        value = {"schema_version": MANIFEST_SCHEMA, "tool_version": __version__,
                 "analysis_status": "complete" if all(r["analysis_status"] == "complete" for r in results) else "partial",
                 "files": records, "errors": [],
                 "trust_note": "A manifest identifies bytes; obtain it through a trusted channel before verification."}
        code = 2 if value["analysis_status"] != "complete" else int(any(r["policy_violation"] for r in results))
    except (OSError, ValueError, TypeError, KeyError, RecursionError) as exc:
        value = {"schema_version": MANIFEST_SCHEMA, "tool_version": __version__,
                 "analysis_status": "failed", "files": [], "errors": [{"message": str(exc)}]}
        code = 2
    print(json.dumps(value, indent=2, allow_nan=False))
    return code


def _verify_command(args):
    from .inventory import read_json, resolve_shards, validate_manifest
    results = []
    try:
        manifest = read_json(args.manifest, args.max_header_bytes)
        root = (args.root or args.manifest.parent).resolve()
        for path, entry in validate_manifest(manifest, root):
            if entry.get("format") == "safetensors-index":
                resolve_shards(path, args.max_header_bytes)
                result = _base_result(path)
                digest = _hash_file(path, args.chunk_bytes, ScanBudget(args.max_bytes, args.max_seconds))
                result.update(structural_status="valid", analysis_status="complete", sha256=digest,
                              format="safetensors-index", policy_violation=digest != entry["sha256"])
            else:
                result = _scan_file(path, chunk_bytes=args.chunk_bytes,
                                    max_header_bytes=args.max_header_bytes, max_bytes=args.max_bytes,
                                    max_seconds=args.max_seconds, expected_sha256=entry["sha256"])
            matches = result["sha256"] == entry["sha256"] and path.stat().st_size == entry["size_bytes"]
            result["manifest_integrity"] = ("incomplete" if result["analysis_status"] != "complete"
                                            else "identical" if matches else "different")
            result["integrity_status"] = result["manifest_integrity"]
            result["policy_violation"] = result["policy_violation"] or result["manifest_integrity"] == "different"
            results.append(result)
    except (OSError, ValueError, TypeError, KeyError, RecursionError) as exc:
        result = _base_result(args.manifest)
        result["errors"] = [{"code": "manifest_error", "phase": "manifest", "message": str(exc)}]
        results.append(result)
    if args.json:
        print(json.dumps([_to_jsonable(r) for r in results], indent=2, allow_nan=False))
    else:
        for result in results:
            _print_human(result)
    return max(_exit_code(r) for r in results)


def _compare_math_command(args):
    from . import arithmetic, comparison

    report = {"schema_version": "weightscan-math-comparison-1", "tool_version": __version__,
              "errors": [], "execution_verified": False}
    budget = ScanBudget(args.max_bytes, args.max_seconds)
    phase = "records"
    try:
        models = (args.before, args.after)
        records = (args.before_run, args.after_run)
        runs = [arithmetic.read_run(path) for path in records]
        parsed, audits, identities = [], [], []
        for side, model, record, (run, record_digest) in zip(("before", "after"), models, records, runs):
            phase = side
            if not model.is_file():
                raise ValueError("Expected a local checkpoint file")
            identities.append(_stat_identity(model))
            parsed.append(parse_file(model, args.max_header_bytes))
            digest = _hash_file(model, args.chunk_bytes, budget)
            item = arithmetic.audit(run, digest, args.require_calculator)
            report[side] = {"file": str(model), "format": parsed[-1].format,
                            "model_sha256": digest, "record": str(record), "record_sha256": record_digest,
                            "recorded_model_sha256": run["model_sha256"],
                            "model_hash_matches": item["model_hash_matches"], "size_bytes": identities[-1][2]}
            if not item["model_hash_matches"]:
                raise ValueError(f"The {side} record SHA-256 does not match its checkpoint")
            audits.append(item)
        phase = "pairing"
        outcome = comparison.compare(*audits, args.require_calculator)
        phase = "tensors"
        changes = comparison.tensor_changes(*parsed, args.chunk_bytes, budget)
        budget.consume()
        if identities != [_stat_identity(model) for model in models]:
            raise ValueError("A checkpoint changed during comparison")
        report.update(outcome, tensors=changes)
    except (OSError, ValueError, OverflowError, RecursionError) as exc:
        code = ("resource_limit" if isinstance(exc, ResourceLimit) else
                "unsupported" if isinstance(exc, UnsupportedFormat) else f"{phase}_error")
        report.update(analysis_status="failed", decision={"exit_code": 2, "reasons": [code]},
                      errors=[{"phase": phase, "code": code, "message": str(exc)}])
    report["processing_bytes_read"] = budget.bytes_read
    if args.json:
        print(json.dumps(report, indent=2, allow_nan=False))
    else:
        comparison.print_comparison(report)
    return report["decision"]["exit_code"]


def _map_sensitivity_command(args):
    from .sensitivity import sensitivity

    schema = "weightscan-interaction-1" if args.pair else "weightscan-sensitivity-1"
    report = {"schema_version": schema, "tool_version": __version__,
              "errors": [], "execution_verified": False}
    budget = ScanBudget(args.max_bytes, args.max_seconds)
    try:
        result = sensitivity((args.source, args.source_run), (args.baseline, args.baseline_run),
                             args.variant, args.repeat_run, args.chunk_bytes, args.max_header_bytes, budget,
                             pair=args.pair, pair_repeat_run=args.pair_repeat_run)
        report.update(result, analysis_status="complete",
                      decision={"exit_code": 0, "reasons": ["isolated_restorations"]})
    except (OSError, ValueError, OverflowError, RecursionError) as exc:
        code = ("resource_limit" if isinstance(exc, ResourceLimit) else
                "unsupported" if isinstance(exc, UnsupportedFormat) else "invalid_experiment")
        report.update(analysis_status="failed", decision={"exit_code": 2, "reasons": [code]},
                      errors=[{"code": code, "message": str(exc)}])
    report["processing_bytes_read"] = budget.bytes_read
    if args.json:
        print(json.dumps(report, indent=2, allow_nan=False))
    elif report["errors"]:
        print(f"Cannot map sensitivity  {_safe(report['errors'][0]['message'])}")
    else:
        scores = next(iter(report["variants"].values()))["scores"]["all"]
        print(f"Source {scores['source_correct']}/{scores['total']} correct  |  "
              f"baseline {scores['baseline_correct']}/{scores['total']}  |  "
              f"{scores['source_losses']} recoverable answers")
        print(f"Tested {report['tested_tensors']} of {report['changed_tensors']} changed tensors  |  "
              f"baseline repeat {'matched' if report['baseline_repeat'] else 'not supplied'}")
        print(" Net   Recovered   Other gains   Lost   Wrong to wrong   Restored tensor")
        rows = list(report["variants"].items())
        if args.pair:
            rows.append(("Both together", report["pair"]))
        for name, row in rows:
            s = row["scores"]["all"]
            print(f"{s['net_correct']:+4} {len(s['recovered']):11} {len(s['other_gains']):13}"
                  f" {len(s['lost']):6} {len(s['wrong_to_wrong']):16}   {_safe(name)}")
        if args.pair:
            joint = report["pair"]
            effects = joint["interactions"]["all"]
            print(f"Pair {joint['scores']['all']['variant_correct']}/{scores['total']} correct  |  "
                  f"{effects['vs_best_single']:+} vs best single  |  "
                  f"interaction {effects['interaction_correct']:+}  |  "
                  f"pair repeat {'matched' if joint['repeat'] else 'not supplied'}")
            print(f"Shared single gains {len(effects['shared_single_gains'])}  |  "
                  f"pair-only gains {len(effects['pair_only_gains'])}  |  "
                  f"single gains lost {len(effects['lost_single_gains'])}  |  "
                  f"pair-only losses {len(effects['pair_only_losses'])}")
        print("Scores describe supplied records. Execution and internal mechanisms remain unverified.")
    return report["decision"]["exit_code"]


def _audit_math_command(args):
    from . import arithmetic

    phase = "record"
    try:
        # Check the small input before spending time reading a potentially large model.
        if args.record is not None:
            run, record_digest = arithmetic.read_run(args.record)
        phase = "model"
        if not args.model.is_file():
            raise ValueError("Expected a local model file")
        budget = ScanBudget(args.max_bytes, args.max_seconds)
        before = _stat_identity(args.model)
        parsed = parse_file(args.model, args.max_header_bytes)
        digest = _hash_file(args.model, args.chunk_bytes, budget)
        if _stat_identity(args.model) != before:
            raise ValueError("Model changed during hashing")
        if args.template:
            protocol = (dict.fromkeys(("runtime", "prompt_template", "decoding", "tools"), "")
                        if args.expanded or args.controls or args.holdout or args.interaction else None)
            suite = (arithmetic.INTERACTION_SUITE if args.interaction else
                     arithmetic.HOLDOUT_SUITE if args.holdout else
                     arithmetic.CONTROL_SUITE if args.controls else arithmetic.SUITE)
            print(json.dumps(arithmetic.template(digest, protocol, suite=suite), indent=2))
            return 0
        report = arithmetic.audit(run, digest, args.require_calculator)
        report.update(file=str(args.model), format=parsed.format, record=str(args.record),
                      record_sha256=record_digest)
    except (OSError, ValueError, OverflowError, RecursionError) as exc:
        reason = ("resource_limit" if isinstance(exc, ResourceLimit) else
                  "unsupported" if isinstance(exc, UnsupportedFormat) else f"{phase}_error")
        report = {"schema_version": arithmetic.REPORT_SCHEMA, "tool_version": __version__,
                  "file": str(args.model), "analysis_status": "failed",
                  "model_hash_matches": None, "summary": None, "cases": [],
                  "decision": {"exit_code": 2, "reasons": [reason]},
                  "errors": [{"phase": phase, "code": reason, "message": str(exc)}]}
    if args.json or args.template:
        print(json.dumps(report, indent=2, allow_nan=False))
    elif report["errors"]:
        print(f"Cannot audit {phase}  {_safe(report['errors'][0]['message'])}")
    else:
        arithmetic.print_audit(report)
    return report["decision"]["exit_code"]


def _positive_int(value):
    n = int(value)
    if n <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return n


def _positive_float(value):
    import math
    n = float(value)
    if not math.isfinite(n) or n <= 0:
        raise argparse.ArgumentTypeError("must be positive and finite")
    return n


def _sha256(value):
    if len(value) != 64 or any(c not in "0123456789abcdefABCDEF" for c in value):
        raise argparse.ArgumentTypeError("expected 64 hexadecimal SHA-256 characters")
    return value.lower()


def main(argv=None):
    parser = argparse.ArgumentParser(prog="weightscan", description="Offline model-file integrity and experimental weight inspection. No model code is executed.")
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)
    scan = sub.add_parser("scan", help="inspect model files")
    scan.add_argument("paths", nargs="+", type=Path)
    scan.add_argument("--reference", type=Path)
    scan.add_argument("--expected-sha256", type=_sha256, help="trusted exact artifact digest")
    diff = sub.add_parser("diff", help="compare an exact trusted reference and candidate")
    diff.add_argument("reference", type=Path)
    diff.add_argument("candidate", type=Path)
    inventory = sub.add_parser("inventory", help="emit an offline hash manifest for a file, directory, or safetensors shard index")
    inventory.add_argument("path", type=Path)
    verify = sub.add_parser("verify", help="verify files against a manifest from a trusted channel")
    verify.add_argument("manifest", type=Path)
    verify.add_argument("--root", type=Path, help="directory containing manifest members; defaults to manifest parent")
    verify.add_argument("--json", action="store_true")
    audit = sub.add_parser("audit-math", help="check recorded arithmetic against a local model digest",
                           description="Check recorded answers, equations and direct calculator calls offline. "
                                       "This command never runs the model.")
    audit.add_argument("model", type=Path, help="local safetensors or GGUF file")
    audit.add_argument("record", type=Path, nargs="?", help="completed math run JSON")
    audit.add_argument("--template", action="store_true", help="print a blank run as JSON for this model")
    suites = audit.add_mutually_exclusive_group()
    suites.add_argument("--expanded", action="store_true", help="with --template, create 60 paired questions and protocol fields")
    suites.add_argument("--controls", action="store_true", help="with --template, create 60 paired questions plus 30 easier controls")
    suites.add_argument("--holdout", action="store_true", help="with --template, create 60 separate addition and multiplication questions")
    suites.add_argument("--interaction", action="store_true", help="with --template, create 120 interaction validation questions")
    compare = sub.add_parser("compare-math", help="compare checkpoint tensors and paired arithmetic outcomes")
    compare.add_argument("before", type=Path, help="baseline checkpoint")
    compare.add_argument("after", type=Path, help="candidate checkpoint")
    compare.add_argument("--before-run", type=Path, required=True, help="baseline arithmetic record")
    compare.add_argument("--after-run", type=Path, required=True, help="candidate arithmetic record")
    mapping = sub.add_parser("map-sensitivity", help="measure single-tensor restorations and two-tensor interactions")
    mapping.add_argument("source", type=Path, help="checkpoint supplying the original tensors")
    mapping.add_argument("baseline", type=Path, help="modified checkpoint before restorations")
    mapping.add_argument("--source-run", type=Path, required=True)
    mapping.add_argument("--baseline-run", type=Path, required=True)
    mapping.add_argument("--repeat-run", type=Path, help="independent baseline record to check for drift")
    mapping.add_argument("--variant", nargs=2, type=Path, action="append", required=True,
                         metavar=("MODEL", "RUN"), help="one restored checkpoint and its record, repeatable")
    mapping.add_argument("--pair", nargs=2, type=Path, metavar=("MODEL", "RUN"),
                         help="with two --variant entries, also test their joint restoration")
    mapping.add_argument("--pair-repeat-run", type=Path, help="independent repeat of the joint restoration")
    mapping.add_argument("--json", action="store_true", help="include case IDs, operations and numerical changes")
    for command in (audit, compare):
        command.add_argument("--require-calculator", action="store_true",
                             help="require a matching calculator record for every question")
        command.add_argument("--json", action="store_true", help="print the report as JSON")
    for command in (scan, diff, inventory, verify, audit, compare, mapping):
        if command in (scan, diff):
            command.add_argument("--json", action="store_true")
            command.add_argument("--verbose", action="store_true")
        command.add_argument("--chunk-bytes", type=_positive_int, default=CHUNK_BYTES)
        command.add_argument("--max-header-bytes", type=_positive_int, default=MAX_HEADER_BYTES)
        command.add_argument("--max-bytes", type=_positive_int, help="processing bytes, including hashes and reference rereads")
        command.add_argument("--max-seconds", type=_positive_float)
    for command in (scan, diff):
        command.add_argument("--experimental-histogram", action="store_true")
        command.add_argument("--integrity-policy", choices=("artifact", "tensors"), default="artifact",
                             help="artifact requires identical file hash; tensors permits container/metadata changes")
        command.add_argument("--exploratory", action="store_true", help="report reference differences without treating them as policy violations")
    args = parser.parse_args(argv)
    if args.command == "map-sensitivity":
        return _map_sensitivity_command(args)
    if args.command == "compare-math":
        return _compare_math_command(args)
    if args.command == "audit-math":
        if (args.expanded or args.controls or args.holdout or args.interaction) and not args.template:
            audit.error("suite selection applies only to --template")
        if (args.template and args.record) or (not args.template and not args.record):
            audit.error("supply either a completed record or --template")
        if args.template and args.require_calculator:
            audit.error("--require-calculator applies only to completed records")
        return _audit_math_command(args)
    if args.command == "inventory":
        return _inventory_command(args)
    if args.command == "verify":
        return _verify_command(args)
    paths = [args.candidate] if args.command == "diff" else args.paths
    results = [_scan_file(path, args.verbose, args.reference, chunk_bytes=args.chunk_bytes,
                         max_header_bytes=args.max_header_bytes, max_bytes=args.max_bytes,
                         max_seconds=args.max_seconds, experimental_histogram=args.experimental_histogram,
                         integrity_policy=args.integrity_policy, exploratory=args.exploratory,
                         expected_sha256=getattr(args, "expected_sha256", None)) for path in paths]
    if args.json:
        value = [_to_jsonable(r) for r in results]
        print(json.dumps(value[0] if args.command == "diff" else value, indent=2, allow_nan=False))
    else:
        for result in results:
            _print_human(result, args.verbose)
    return max(_exit_code(r) for r in results)


if __name__ == "__main__":
    sys.exit(main())

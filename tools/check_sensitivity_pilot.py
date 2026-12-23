"""Recheck direct answers and record hashes. Model bytes and execution require separate checks."""
import argparse
import hashlib
import json
from math import isqrt, prod
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from weightscan.arithmetic import (CONTROL_SUITE, HOLDOUT_SUITE, INTERACTION_SUITE,
                                   REPLICATION_SUITE, SUITES, expression, template)
from weightscan.formats import unique_object
from weightscan.difficulty import CALIBRATION_SUITE, CHALLENGE_SUITE


def load_report(path):
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_object)


def _groups(suite):
    """Derive the required score groups independently of the reported keys."""
    groups = {"all": set()}
    for key, op, _ in SUITES[suite]:
        groups["all"].add(key)
        groups.setdefault(op, set()).add(key)
        if suite == CONTROL_SUITE:
            groups.setdefault("easy" if key.startswith("easy-") else "original", set()).add(key)
        elif (suite in (CALIBRATION_SUITE, CHALLENGE_SUITE)
              or (suite in (HOLDOUT_SUITE, INTERACTION_SUITE, REPLICATION_SUITE) and op == "add")):
            prefix, category, _ = key.split("-")
            groups.setdefault(f"{prefix}_{category}", set()).add(key)
    return groups


def _matches(actual, expected):
    # In Python, bools and floats can compare equal to integer counts.
    return (isinstance(actual, dict) and actual.keys() == expected.keys()
            and all(type(actual[k]) is type(v) and actual[k] == v for k, v in expected.items()))


def check_interactions(report, group, ids):
    """Recompute the contrast from four individual correctness flags per question."""
    pair = report["pair"]
    a, b = report["variants"].values()
    events = {k: [] for k in ("shared_single_gains", "retained_single_gains", "lost_single_gains",
                              "pair_only_gains", "shared_single_losses", "avoided_single_losses",
                              "pair_only_losses")}
    contrast = 0
    for i, case in enumerate(report["cases"]):
        if case["id"] not in ids:
            continue
        correct = case["expected"]
        base = case["baseline"] == correct
        x, y, joint = (row["answers"][i] == correct for row in (a, b, pair))
        contrast += joint - x - y + base
        flags = (not base and x and y, not base and (x or y) and joint,
                 not base and (x or y) and not joint, not base and not x and not y and joint,
                 base and not x and not y, base and (not x or not y) and joint,
                 base and x and y and not joint)
        for label, flag in zip(events, flags):
            if flag:
                events[label].append(case["id"])
    best = max(item["scores"][group]["variant_correct"] for item in (a, b))
    expected = dict(events, interaction_correct=contrast,
                    vs_best_single=pair["scores"][group]["variant_correct"] - best)
    if not _matches(pair["interactions"][group], expected):
        raise ValueError(f"Interaction mismatch for {group}")


def _scores(name, item, cases, groups):
    if item["scores"].keys() != groups.keys():
        raise ValueError(f"Missing or unexpected score groups for {name}")
    for group, ids in groups.items():
        selection = [(c, v) for c, v in zip(cases, item["answers"]) if c["id"] in ids]
        source = {c["id"] for c, _ in selection if c["source"] == c["expected"]}
        base = {c["id"] for c, _ in selection if c["baseline"] == c["expected"]}
        result = {c["id"] for c, v in selection if v == c["expected"]}
        changed = {c["id"] for c, v in selection if v != c["baseline"]}
        counts = dict(total=len(ids), source_correct=len(source), baseline_correct=len(base),
                      variant_correct=len(result), net_correct=len(result)-len(base),
                      source_losses=len(source-base), changed_answers=len(changed))
        events = dict(recovered=(source-base) & result, lost=base-result,
                      other_gains=result-base-source, wrong_to_wrong=changed-base-result)
        for label, keys in events.items():
            counts[label] = [c["id"] for c, _ in selection if c["id"] in keys]
        if not _matches(item["scores"][group], counts):
            raise ValueError(f"Score mismatch for {name}, {group}")


def _record(name, item, report, answers):
    if not re.fullmatch("[0-9a-f]{64}", item["model_sha256"]):
        raise ValueError(f"Invalid model digest for {name}")
    run = template(item["model_sha256"], report["protocol"], suite=report["suite"])
    if not isinstance(answers, list) or len(answers) != len(run["cases"]):
        raise ValueError(f"Question count mismatch for {name}")
    for case, observed in zip(run["cases"], answers):
        if type(observed) is not int or abs(observed) >= 10**18:
            raise ValueError(f"Invalid integer answer for {name}, {case['id']}")
        case["answer"] = observed
    raw = (json.dumps(run, indent=2) + "\n").encode()
    if hashlib.sha256(raw).hexdigest() != item["record_sha256"]:
        raise ValueError(f"Record digest mismatch for {name}")
    return raw


def _validate(report):
    cases, variants = report["cases"], report["variants"]
    expected_schema = "weightscan-interaction-1" if "pair" in report else "weightscan-sensitivity-1"
    if (report["schema_version"] != expected_schema or report["analysis_status"] != "complete"
            or report["execution_verified"] is not False or report["errors"] != []
            or not _matches(report["decision"], dict(exit_code=0, reasons=["isolated_restorations"]))
            or not isinstance(variants, dict) or not variants
            or type(report["tested_tensors"]) is not int or report["tested_tensors"] != len(variants)
            or not len(variants) <= report["changed_tensors"] <= report["source"]["tensor_count"]):
        raise ValueError("Incomplete or inconsistent report")
    protocol = report["protocol"]
    if (set(protocol) != {"runtime", "prompt_template", "decoding", "tools"}
            or any(not isinstance(v, str) or not v.strip() or len(v) > 2048 for v in protocol.values())
            or protocol["tools"] != "disabled" or protocol["prompt_template"].count("{question}") != 1):
        raise ValueError("Expected a direct-answer protocol with tools disabled")
    suite = report["suite"]
    if suite not in SUITES or not isinstance(cases, list) or len(cases) != len(SUITES[suite]):
        raise ValueError("Invalid suite or case coverage")
    for (key, op, args), row in zip(SUITES[suite], cases):
        answer = {"add": sum, "multiply": prod, "sqrt": lambda x: isqrt(x[0])}[op](args)
        if (row["id"] != key or type(row["expected"]) is not int or row["expected"] != answer
                or row["question"] != expression({"operation": op, "operands": args})):
            raise ValueError(f"Incorrect answer key for {key}")
    records = {}
    for name, role in (("fp16", "source"), ("q4", "baseline")):
        records[name] = _record(name, report[role], report, [row[role] for row in cases])
    if not _matches(report["baseline_repeat"], dict(answers_match=True,
                                                    record_sha256=report["baseline"]["record_sha256"])):
        raise ValueError("This pilot requires an identical baseline repeat")
    records["repeat"] = records["q4"]
    groups = _groups(suite)
    for name, item in variants.items():
        if (not name or Path(name).name != name or "\\" in name or "\x00" in name
                or name in {*records, "pair", "pair-repeat"}):
            raise ValueError("Expected a distinct simple tensor filename")
        records[name] = _record(name, item, report, item["answers"])
        _scores(name, item, cases, groups)
        if (item["source_tensor"]["shape"] != item["baseline_tensor"]["shape"]
                or item["source_tensor"]["nbytes"] - item["baseline_tensor"]["nbytes"] != item["tensor_bytes_added"]):
            raise ValueError(f"Inconsistent restoration size or shape for {name}")
    if "pair" in report:
        pair = report["pair"]
        if (len(variants) != 2 or pair["tensors"] != sorted(variants)
                or not _matches(pair["repeat"], dict(answers_match=True, record_sha256=pair["record_sha256"]))
                or pair["tensor_bytes_added"] != sum(v["tensor_bytes_added"] for v in variants.values())
                or pair["interactions"].keys() != groups.keys()):
            raise ValueError("Pair inputs, repeat or groups differ from the experiment")
        records["pair"] = _record("pair", pair, report, pair["answers"])
        records["pair-repeat"] = records["pair"]
        _scores("pair", pair, cases, groups)
        for group, ids in groups.items():
            check_interactions(report, group, ids)
    return records


def validated_records(report):
    try:
        return _validate(report)
    except (KeyError, IndexError, TypeError, AttributeError) as exc:
        raise ValueError(f"Missing or malformed study evidence ({exc})") from exc


def _emit(report, records, destination):
    if destination:
        destination.mkdir(parents=True)
        for name, raw in records.items():
            with (destination / f"{name}.json").open("xb") as stream:
                stream.write(raw)
    count = len(report["variants"]) + int("pair" in report)
    print(f"{report['suite']}  {count} restorations checked against {len(report['cases'])} answers each")


def check(report, destination):
    """Validate all scores before exporting any reconstructed records."""
    _emit(report, validated_records(report), destination)


def check_replication(folder, export=None):
    """Compare the four verified reports against the fixed experimental design."""
    reference = None
    reports = {}
    for start in (0, 2, 7, 12):
        label = f"pair-{start}-{start + 11}"
        report = load_report(folder / f"{label}-report.json")
        names = {f"blk.{i}.ffn_gate.weight" for i in (start, start + 11)}
        if (report.get("suite") != REPLICATION_SUITE or "pair" not in report
                or set(report.get("variants", {})) != names):
            raise ValueError(f"Unexpected targets or question set for {label}")
        records = validated_records(report)
        common = [report[k] for k in ("source", "baseline", "baseline_repeat", "protocol", "cases")]
        for row in report["variants"].values():
            if row["tensor_bytes_added"] != 6264832:
                raise ValueError(f"Unexpected single restoration cost for {label}")
        common.extend([report["pair"]["size_bytes"], report["pair"]["tensor_bytes_added"]])
        if reference is not None and common != reference:
            raise ValueError(f"Unmatched inputs or file sizes for {label}")
        reference = common
        reports[label] = report, records
    for label, (report, records) in reports.items():
        _emit(report, records, export / label if export else None)
        scores = report["pair"]["scores"]["all"]
        effects = report["pair"]["interactions"]["all"]
        print(f"{label}  {scores['variant_correct']}/{scores['total']} correct  "
              f"change {scores['net_correct']:+}  interaction {effects['interaction_correct']:+}  "
              f"pair-only gains {len(effects['pair_only_gains'])}")


def check_published(folder, export=None):
    """Pin study membership so an internally consistent subset cannot silently replace a sweep."""
    gates = {f"blk.{i}.ffn_gate.weight" for i in (0, 11)}
    sweep = {"output.weight", "token_embd.weight"}
    sweep.update(f"blk.{i}.ffn_gate.weight" for i in range(24))
    sweep.update(f"blk.{i}.{role}.weight" for i in (0, 11, 22)
                 for role in ("attn_q", "attn_k", "attn_v", "attn_output", "ffn_down", "ffn_up"))
    studies = {"sensitivity/map": (CONTROL_SUITE, sweep), "sensitivity/holdout": (HOLDOUT_SUITE, gates),
               "interaction/controls": (CONTROL_SUITE, gates), "interaction/holdout": (HOLDOUT_SUITE, gates),
               "interaction/interaction": (INTERACTION_SUITE, gates)}
    reports = {}
    for study, (suite, names) in studies.items():
        report = load_report(folder / f"{study}.json")
        paired = study.startswith("interaction/")
        if (report.get("suite") != suite or set(report.get("variants", {})) != names
                or ("pair" in report) != paired):
            raise ValueError(f"Unexpected suite, tensors or pair for {study}")
        reports[study] = report, validated_records(report)

    # The first two joint experiments promise exact reproduction of earlier
    # source, baseline and single-gate records on their shared questions.
    for old, new in (("map", "controls"), ("holdout", "holdout")):
        original = reports[f"sensitivity/{old}"][0]
        joint = reports[f"interaction/{new}"][0]
        if (any(original[k] != joint[k] for k in ("source", "baseline", "protocol", "cases"))
                or any(original["variants"][name] != joint["variants"][name] for name in gates)):
            raise ValueError(f"Replayed inputs differ for {new}")
    for study, (report, records) in reports.items():
        destination = Path("pairs") if "pair" in report else Path(".")
        _emit(report, records, export / destination / Path(study).name if export else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, help="recreate the original record bytes under a new directory")
    parser.add_argument("--replication", type=Path, help="also check a directory of four matched replication reports")
    args = parser.parse_args()
    check_published(ROOT / "docs" / "pilot", args.export)
    if args.replication:
        check_replication(args.replication, args.export / "replication" if args.export else None)

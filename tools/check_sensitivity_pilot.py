"""Recheck the published direct answers and optionally reconstruct the run files."""
import argparse
import hashlib
import json
from math import isqrt, prod
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from weightscan.arithmetic import expression, template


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
    if expected != pair["interactions"][group]:
        raise ValueError(f"Interaction mismatch for {group}")


def check(report, destination):
    if report["analysis_status"] != "complete" or report["tested_tensors"] != len(report["variants"]):
        raise ValueError("Incomplete report")
    cases = report["cases"]
    variants = report["variants"].copy()
    if "pair" in report:
        pair = report["pair"]
        if (len(variants) != 2 or pair["tensors"] != sorted(variants)
                or pair["repeat"]["record_sha256"] != pair["record_sha256"]
                or pair["tensor_bytes_added"] != sum(v["tensor_bytes_added"] for v in variants.values())):
            raise ValueError("Pair inputs or repeat differ from the experiment")
        variants["pair"] = pair
    if destination:
        destination.mkdir(parents=True)
    for name, item in [("fp16", report["source"]), ("q4", report["baseline"]), *variants.items()]:
        run = template(item["model_sha256"], report["protocol"], suite=report["suite"])
        if len(run["cases"]) != len(cases) or len(item.get("answers", cases)) != len(cases):
            raise ValueError("Question count mismatch")
        for i, (question, row) in enumerate(zip(run["cases"], cases)):
            a = question["operands"]
            answer = {"add": sum, "multiply": prod, "sqrt": lambda x: isqrt(x[0])}[question["operation"]](a)
            if (row["id"] != question["id"] or answer != row["expected"]
                    or row["question"] != expression(question)):
                raise ValueError(f"Incorrect answer key for {question['id']}")
            if name in variants:
                observed = item["answers"][i]
            else:
                observed = row["source" if name == "fp16" else "baseline"]
            question["answer"] = observed
        raw = (json.dumps(run, indent=2) + "\n").encode()
        if hashlib.sha256(raw).hexdigest() != item["record_sha256"]:
            raise ValueError(f"Record digest mismatch for {name}")
        if destination:
            if Path(name).name != name or "\\" in name:
                raise ValueError("Expected a simple filename")
            with (destination / f"{name}.json").open("xb") as stream:
                stream.write(raw)
            if name == "q4":
                (destination / "repeat.json").write_bytes(raw)
            elif name == "pair":
                (destination / "pair-repeat.json").write_bytes(raw)
    if report["baseline_repeat"]["record_sha256"] != report["baseline"]["record_sha256"]:
        raise ValueError("This pilot expects identical baseline and repeat records")
    for name, item in variants.items():
        for group, scores in item["scores"].items():
            def included(case):
                key = case["id"]
                return {"all": True, "easy": key.startswith("easy-"), "original": not key.startswith("easy-"),
                        "holdout_add": key.startswith("holdout-add-"), "holdout_carry": key.startswith("holdout-carry-"),
                        "interaction_plain": key.startswith("interaction-plain-"),
                        "interaction_carry": key.startswith("interaction-carry-"),
                        "interaction_long": key.startswith("interaction-long-"),
                        "multiply": " * " in case["question"], "add": " + " in case["question"],
                        "sqrt": case["question"].startswith("sqrt(")}[group]

            selection = [(c, v) for c, v in zip(cases, item["answers"]) if included(c)]
            ids = {c["id"] for c, _ in selection}
            source = {c["id"] for c, _ in selection if c["source"] == c["expected"]}
            base = {c["id"] for c, _ in selection if c["baseline"] == c["expected"]}
            result = {c["id"] for c, v in selection if v == c["expected"]}
            changed = {c["id"] for c, v in selection if v != c["baseline"]}
            counts = dict(total=len(ids), source_correct=len(source), baseline_correct=len(base),
                          variant_correct=len(result), net_correct=len(result)-len(base),
                          source_losses=len(source-base), changed_answers=len(changed))
            events = dict(recovered=(source-base) & result, lost=base-result,
                          other_gains=result-base-source, wrong_to_wrong=changed-base-result)
            if (any(scores[k] != v for k, v in counts.items())
                    or any(sorted(scores[k]) != sorted(v) for k, v in events.items())):
                raise ValueError(f"Score mismatch for {name}, {group}")
            if name == "pair":
                check_interactions(report, group, ids)
    print(f"{report['suite']}  {len(variants)} restorations checked against {len(cases)} answers each")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, help="recreate the original record bytes under a new directory")
    args = parser.parse_args()
    for study in ("map", "holdout"):
        path = ROOT / "docs" / "pilot" / "sensitivity" / f"{study}.json"
        check(json.loads(path.read_text(encoding="utf-8")), args.export / study if args.export else None)
    for study in ("controls", "holdout", "interaction"):
        path = ROOT / "docs" / "pilot" / "interaction" / f"{study}.json"
        destination = args.export / "pairs" / study if args.export else None
        check(json.loads(path.read_text(encoding="utf-8")), destination)

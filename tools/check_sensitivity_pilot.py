"""Recheck the published direct answers and optionally reconstruct the run files."""
import argparse
import hashlib
import json
from math import isqrt, prod
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from weightscan.arithmetic import template


def check(report, destination):
    if report["analysis_status"] != "complete" or report["tested_tensors"] != len(report["variants"]):
        raise ValueError("Incomplete report")
    cases = report["cases"]
    variants = report["variants"]
    if destination:
        destination.mkdir(parents=True)
    for name, item in [("fp16", report["source"]), ("q4", report["baseline"]), *variants.items()]:
        run = template(item["model_sha256"], report["protocol"], suite=report["suite"])
        if len(run["cases"]) != len(cases) or len(item.get("answers", cases)) != len(cases):
            raise ValueError("Question count mismatch")
        for i, (question, row) in enumerate(zip(run["cases"], cases)):
            a = question["operands"]
            answer = {"add": sum, "multiply": prod, "sqrt": lambda x: isqrt(x[0])}[question["operation"]](a)
            if row["id"] != question["id"] or answer != row["expected"]:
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
    if report["baseline_repeat"]["record_sha256"] != report["baseline"]["record_sha256"]:
        raise ValueError("This pilot expects identical baseline and repeat records")
    for name, item in variants.items():
        for group, scores in item["scores"].items():
            def included(case):
                key = case["id"]
                return {"all": True, "easy": key.startswith("easy-"), "original": not key.startswith("easy-"),
                        "holdout_add": key.startswith("holdout-add-"), "holdout_carry": key.startswith("holdout-carry-"),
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
    print(f"{report['suite']}  {len(variants)} restorations checked against {len(cases)} answers each")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, help="recreate the original record bytes under a new directory")
    args = parser.parse_args()
    for study in ("map", "holdout"):
        path = ROOT / "docs" / "pilot" / "sensitivity" / f"{study}.json"
        check(json.loads(path.read_text(encoding="utf-8")), args.export / study if args.export else None)

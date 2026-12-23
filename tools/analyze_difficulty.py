"""Reproduce band selection and score the 1.5B challenge from local evidence."""
import argparse
import json
from pathlib import Path
import re
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_transfer import (PILOT, RESAMPLES, SEED, STARTS, contrasts, estimate,
                              load_cell, sample_indices)
from check_sensitivity_pilot import load_report, validated_records
from weightscan.arithmetic import SUITES, read_run
from weightscan.difficulty import (BANDS, CALIBRATION, CALIBRATION_SUITE,
                                   CHALLENGE, CHALLENGE_SUITE, SELECTED)


STUDY = PILOT / "difficulty"
RECIPES = ("pure", "mixed")


def select_bands(scores):
    """Rank by distance from 65% in each baseline, with stable design-order ties."""
    def distance(band):
        # 65% of 12 is 39/5. Use integers to avoid rounding ties differently.
        return sum(abs(5 * scores[name][band] - 39) for name in RECIPES)

    order = sorted(BANDS, key=distance)
    selected = []
    for op in ("add", "multiply"):
        selected.extend([band for band in order if BANDS[band][0] == op][:2])
    return tuple(selected)


def calibration(folder):
    """Compute selection using only unmodified models with the original protocol."""
    scores, hashes = {}, {}
    for name in RECIPES:
        prior = load_report(PILOT / "transfer" / f"large-{name}" / "pair-0-11-report.json")
        run, hashes[name] = read_run(folder / f"{name}.json")
        if (run.get("suite") != CALIBRATION_SUITE or run.get("protocol") != prior["protocol"]
                or run["model_sha256"] != prior["baseline"]["model_sha256"]):
            raise ValueError(f"Unexpected {name} calibration model, protocol or suite")
        counts = dict.fromkeys(BANDS, 0)
        for case in run["cases"]:
            if case["calculator"] is not None or case["steps"] or case["answer"] < 0:
                raise ValueError("Expected direct nonnegative integer answers")
            a, b = case["operands"]
            expected = a + b if case["operation"] == "add" else a * b
            counts[case["id"].split("-")[1]] += int(case["answer"] == expected)
        scores[name] = counts
    return {"scores": scores, "selected": list(select_bands(scores)), "record_sha256": hashes}


def check_split():
    def keys(problems):
        return {(op, tuple(sorted(args))) for _, op, args in problems}

    earlier = set().union(*(keys(problems) for suite, problems in SUITES.items()
                            if suite not in (CALIBRATION_SUITE, CHALLENGE_SUITE)))
    split = keys(CALIBRATION + CHALLENGE)
    if len(split) != 240 or earlier & split:
        raise ValueError("Expected 240 distinct new problems, including reversed operands")


def check_previous(reports, name):
    """Reusing the exact same models makes this a change of questions only."""
    originals = load_cell(PILOT / "transfer" / f"large-{name}", f"large-{name}")
    for report, original in zip(reports, originals):
        if report["protocol"] != original["protocol"]:
            raise ValueError("Changed protocol since the transfer study")
        checkpoints = [(report[k], original[k]) for k in ("source", "baseline", "pair")]
        checkpoints.extend((v, original["variants"][k]) for k, v in report["variants"].items())
        for item, old in checkpoints:
            if any(item[field] != old[field] for field in ("model_sha256", "size_bytes")):
                raise ValueError(f"Different {name} checkpoint from transfer study")
            if "restored_tensor_sha256" in old and any(item[field] != old[field] for field in
                                                        ("restored_tensor_sha256", "baseline_tensor_sha256")):
                raise ValueError("Changed gate weights since the transfer study")


def all_singles(folder, reports, *, full_map):
    """Validate all additional gate reports against the common pair-study baseline."""
    first = reports[0]
    singles = {int(name.split(".")[1]): item for r in reports for name, item in r["variants"].items()}
    known = {r["pair"]["model_sha256"] for r in reports}
    known.update(first[k]["model_sha256"] for k in ("source", "baseline"))
    known.update(v["model_sha256"] for v in singles.values())
    reference = singles[0]
    remaining = set(range(28)) - singles.keys() if full_map else set()
    if {path.name for path in folder.glob("gate-*-report.json")} != {
            f"gate-{block}-report.json" for block in remaining}:
        raise ValueError("Unexpected, missing or duplicate single-gate reports")
    for block in sorted(remaining):
        report = load_report(folder / f"gate-{block}-report.json")
        validated_records(report)
        name = f"blk.{block}.ffn_gate.weight"
        if ("pair" in report or set(report["variants"]) != {name}
                or any(report[k] != first[k] for k in ("suite", "source", "baseline", "baseline_repeat",
                                                       "changed_tensors", "protocol", "cases"))):
            raise ValueError(f"Unmatched gate report for block {block}")
        item = report["variants"][name]
        layout = ("source_tensor", "baseline_tensor", "tensor_bytes_added", "size_bytes", "tensor_count", "format")
        if item["model_sha256"] in known or any(item[k] != reference[k] for k in layout):
            raise ValueError(f"Reused checkpoint or unequal gate cost at block {block}")
        known.add(item["model_sha256"])
        singles[block] = item
    for field in ("restored_tensor_sha256", "baseline_tensor_sha256"):
        hashes = [item.get(field) for item in singles.values()]
        if (any(not isinstance(h, str) or not re.fullmatch("[0-9a-f]{64}", h) for h in hashes)
                or len(set(hashes)) != len(singles)):
            raise ValueError(f"Invalid or duplicate {field} in the gate map")
    return dict(sorted(singles.items()))


def score(item):
    totals = item["scores"]["all"]
    return {"correct": totals["variant_correct"], "gain": totals["net_correct"],
            "fixed": len(totals["recovered"]) + len(totals["other_gains"]),
            "lost": len(totals["lost"]), "recovered": len(totals["recovered"]),
            "by_band": {b: item["scores"][f"challenge_{b}"]["variant_correct"] for b in SELECTED}}


def answer_changes(report):
    """Retain every question whose correctness changes among the four target runs."""
    rows = []
    pair = report["pair"]
    for i, case in enumerate(report["cases"]):
        answers = {"baseline": case["baseline"],
                   "gate_0": report["variants"]["blk.0.ffn_gate.weight"]["answers"][i],
                   "gate_11": report["variants"]["blk.11.ffn_gate.weight"]["answers"][i],
                   "pair": pair["answers"][i]}
        if len({x == case["expected"] for x in answers.values()}) == 2:
            rows.append({**case, **answers})
    return rows


def condition(folder, name, samples):
    reports = load_cell(folder, f"large-{name}", suite=CHALLENGE_SUITE)
    check_previous(reports, name)
    singles = all_singles(folder, reports, full_map=name == "mixed")
    first = reports[0]
    pairs = {}
    for i, r in zip(STARTS, reports):
        pair = r["pair"]
        interaction = pair["interactions"]["all"]["interaction_correct"]
        pairs[f"{i}+{i+11}"] = dict(score(pair), interaction=interaction)
    expected = np.array([case["expected"] for case in first["cases"]])
    base = np.array([case["baseline"] for case in first["cases"]]) == expected
    gate0 = np.array(singles[0]["answers"]) == expected
    pair = np.array(first["pair"]["answers"]) == expected
    effects = contrasts(reports)
    effects["vs_gate_0"] = (pair.astype(int) - gate0, 1)
    effects["gate_0_gain"] = (gate0.astype(int) - base, 1)
    totals = first["pair"]["scores"]
    result = {
        "fp16": totals["all"]["source_correct"], "baseline": totals["all"]["baseline_correct"],
        "source_losses": totals["all"]["source_losses"],
        "fp16_by_band": {b: totals[f"challenge_{b}"]["source_correct"] for b in SELECTED},
        "baseline_by_band": {b: totals[f"challenge_{b}"]["baseline_correct"] for b in SELECTED},
        "bytes_per_gate": singles[0]["tensor_bytes_added"],
        "pairs": pairs, "gates": {str(i): score(item) for i, item in singles.items()},
        "effects": {label: estimate(v, samples, d) for label, (v, d) in effects.items()},
        "target_changes": answer_changes(first),
    }
    return result, effects, (first["source"], [c["source"] for c in first["cases"]])


def summarize(folder=STUDY):
    check_split()
    selection = calibration(folder / "calibration")
    if selection["selected"] != list(SELECTED):
        raise ValueError("Calibration no longer selects the frozen challenge bands")
    samples = sample_indices(CHALLENGE)
    pure, p, source = condition(folder / "pure", "pure", samples)
    mixed, m, other_source = condition(folder / "mixed", "mixed", samples)
    if source != other_source:
        raise ValueError("The FP16 reference differs across recipes")
    return {"suite": CHALLENGE_SUITE, "resamples": RESAMPLES, "seed": SEED,
            "calibration": selection, "pure": pure, "mixed": mixed,
            "mixed_minus_pure": {k: estimate(v - p[k][0], samples, d) for k, (v, d) in m.items()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=STUDY, help="root of the new study")
    parser.add_argument("--selection", action="store_true", help="only score the calibration runs")
    parser.add_argument("--check", action="store_true", help="compare with the published summary")
    args = parser.parse_args()
    if args.selection and args.check:
        parser.error("Choose either --selection or --check")
    result = calibration(args.folder / "calibration") if args.selection else summarize(args.folder)
    if args.check:
        if result != load_report(args.folder / "summary.json"):
            raise SystemExit("Challenge evidence and summary disagree")
        print("Verified band selection, both matched studies and the 28-gate map")
    else:
        print(json.dumps(result, indent=2, allow_nan=False))

"""Verify and summarize the 2 x 2 Qwen gate transfer experiment offline."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_sensitivity_pilot import validated_records, load_report
from transfer_gates import SOURCES, STARTS
from weightscan.arithmetic import REPLICATION_SUITE, REPLICATION_PROBLEMS


PILOT = Path(__file__).resolve().parents[1] / "docs" / "pilot"
CELLS = {
    "small-pure": ("0.5B", "Q4_0"),
    "small-mixed": ("0.5B", "Q4_K_M"),
    "large-pure": ("1.5B", "Q4_0"),
    "large-mixed": ("1.5B", "Q4_K_M"),
}
# Each entry specifies the name, elements and bytes per encoded block.
ENCODINGS = {"Q4_0": ("Q4_0", 32, 18), "GGML_TYPE_6": ("Q5_0", 32, 22),
             "GGML_TYPE_12": ("Q4_K", 256, 144)}
SHAPES = {"0.5B": [896, 4864], "1.5B": [1536, 8960]}
QUANTIZER = "5f21ae9cec6bc4e5c9cb8ebb56c283777e079d5ace64d21ff124ed4e2c0fadb3"
# Pin the observed layouts for this particular quantizer and the two FP16 inputs.
# Counting only the gates would miss changes to other matrices in the baseline.
STORAGE_COUNTS = {
    "small-mixed": {"F32": 121, "GGML_TYPE_6": 133, "GGML_TYPE_8": 13,
                    "GGML_TYPE_12": 12, "GGML_TYPE_14": 12},
    "large-pure": {"F32": 141, "GGML_TYPE_2": 198},
    "large-mixed": {"F32": 141, "GGML_TYPE_12": 169, "GGML_TYPE_14": 29},
}
SEED = 202611
RESAMPLES = 20000


def load_cell(folder, key, *, suite=REPLICATION_SUITE):
    """Validate the records and ensure we compare matched interventions."""
    size, recipe = CELLS[key]
    blocks = 24 if size == "0.5B" else 28
    reference, layout = None, None
    interventions = set()
    reports = []
    for start in STARTS:
        label = f"pair-{start}-{start + 11}"
        report = load_report(folder / f"{label}-report.json")
        validated_records(report)
        names = {f"blk.{i}.ffn_gate.weight" for i in (start, start + 11)}
        if (report["suite"] != suite or "pair" not in report
                or set(report["variants"]) != names
                or report["source"]["model_sha256"] != SOURCES[size]
                or report["changed_tensors"] != 7 * blocks + 2):
            raise ValueError(f"{key}/{label} has unexpected targets, suite or FP16 source")
        common = [report[k] for k in ("source", "baseline", "baseline_repeat", "protocol", "cases")]
        if reference is not None and reference != common:
            raise ValueError(f"{key} controls differ in source, baseline, protocol or questions")
        reference = common
        base_bytes = report["baseline"]["size_bytes"]
        trials = [report["pair"], *report["variants"].values()]
        checkpoints = [report["source"], report["baseline"], *trials]
        if (any(item["format"] != "gguf" or item["tensor_count"] != 12 * blocks + 3 for item in checkpoints)
                or len({item["model_sha256"] for item in checkpoints}) != len(checkpoints)):
            raise ValueError(f"Inconsistent or duplicate checkpoints for {label}")
        for item in trials:
            if item["model_sha256"] in interventions:
                raise ValueError(f"Reused intervention checkpoint in {key}/{label}")
            interventions.add(item["model_sha256"])
            if item["size_bytes"] - base_bytes != item["tensor_bytes_added"]:
                raise ValueError(f"{label} file delta differs from the recorded intervention")
        for row in report["variants"].values():
            src, base = row["source_tensor"], row["baseline_tensor"]
            shape = SHAPES[size]
            elements = shape[0] * shape[1]
            if layout is not None and layout != base:
                raise ValueError(f"{key} controls have unequal gate layouts")
            layout = base
            if base["dtype"] not in ENCODINGS:
                raise ValueError(f"Unexpected gate encoding in {key}")
            dtype, width, length = ENCODINGS[base["dtype"]]
            if (src != dict(dtype="F16", shape=shape, nbytes=elements * 2)
                    or base["nbytes"] != elements // width * length
                    or dtype != {"small-pure": "Q4_0", "large-pure": "Q4_0",
                                 "small-mixed": "Q5_0", "large-mixed": "Q4_K"}[key]):
                raise ValueError(f"Inconsistent gate encoding in {key}")
        reports.append(report)
    first = reports[0]
    if key == "small-pure":
        if first["baseline"]["model_sha256"] != "fbf0f0348be09e5b163d25de24c8a8d499d708795eb6a64b8c3f5774428a0513":
            raise ValueError("Reference conversion differs from the published baseline")
    else:
        meta = load_report(folder / "conversion.json")
        counts = meta["storage_counts"]
        if (meta["recipe"] != recipe or meta["size"] != size or meta["blocks"] != blocks
                or meta["quantizer_sha256"] != QUANTIZER
                or f"sha256={meta['server_sha256']} " not in first["protocol"]["runtime"]
                or meta["source_sha256"] != SOURCES[size]
                or meta["baseline_sha256"] != first["baseline"]["model_sha256"]
                or counts != STORAGE_COUNTS[key] or any(type(n) is not int for n in counts.values())):
            raise ValueError(f"Inconsistent conversion details for {key}")
    return reports


def sample_indices(problems=REPLICATION_PROBLEMS):
    """Use the same question indices across every condition, including all controls."""
    rng = np.random.RandomState(SEED)
    groups = {}
    for i, (name, _, _) in enumerate(problems):
        groups.setdefault(name.split("-")[1], []).append(i)
    if len(groups) != 4 or any(len(ids) != 30 for ids in groups.values()):
        raise ValueError("Expected four groups of 30 questions")
    return np.column_stack([rng.choice(ids, (RESAMPLES, len(ids))) for ids in groups.values()])


def estimate(values, samples, denominator=1):
    """Resample integer differences before dividing to avoid rounding artifacts."""
    draws = values[samples].sum(axis=1)
    lo, hi = np.percentile(draws, [2.5, 97.5]) / denominator
    return {"answers": round(int(values.sum()) / denominator, 2),
            "range_95": [round(float(lo), 2), round(float(hi), 2)]}


def contrasts(reports):
    cases = reports[0]["cases"]
    expected = np.array([c["expected"] for c in cases])
    baseline = (np.array([c["baseline"] for c in cases]) == expected).astype(int)
    pairs = np.array([r["pair"]["answers"] for r in reports]) == expected
    singles = np.array([v["answers"] for v in reports[0]["variants"].values()]) == expected
    return {"gain": (pairs[0] - baseline, 1),
            "vs_mean_control": (3 * pairs[0] - pairs[1:].sum(axis=0), 3),
            "interaction": (pairs[0] - singles.sum(axis=0) + baseline, 1)}


def summarize(pilot=PILOT):
    samples = sample_indices()
    cells, comparisons, sources, changes = {}, {}, {}, {}
    protocol = None
    baseline_successes = {}
    for key, (size, recipe) in CELLS.items():
        folder = pilot / "replication" if key == "small-pure" else pilot / "transfer" / key
        reports = load_cell(folder, key)
        first = reports[0]
        if protocol is not None and first["protocol"] != protocol:
            raise ValueError("Protocols differ across conditions")
        protocol = first["protocol"]
        source = [first["source"], [c["source"] for c in first["cases"]],
                  {k: v["restored_tensor_sha256"] for r in reports for k, v in r["variants"].items()}]
        if sources.setdefault(size, source) != source:
            raise ValueError("FP16 results differ between recipes")
        changes[key] = contrasts(reports)
        baseline_successes[key] = {c["id"] for c in first["cases"] if c["baseline"] == c["expected"]}
        rows = []
        for start, report in zip(STARTS, reports):
            pair = report["pair"]
            score = pair["scores"]["all"]
            effects = pair["interactions"]["all"]
            rows.append({"blocks": [start, start + 11],
                         "singles": [report["variants"][f"blk.{n}.ffn_gate.weight"]["scores"]["all"]["variant_correct"]
                                     for n in (start, start + 11)],
                         "correct": score["variant_correct"], "gain": score["net_correct"],
                         "fixed": len(score["recovered"]) + len(score["other_gains"]),
                         "lost": len(score["lost"]), "recovered": len(score["recovered"]),
                         "pair_only": len(effects["pair_only_gains"]),
                         "interaction": effects["interaction_correct"]})
        score = first["pair"]["scores"]["all"]
        gate = next(iter(first["variants"].values()))["baseline_tensor"]
        cells[key] = {
            "size": size, "recipe": recipe, "gate_storage": ENCODINGS[gate["dtype"]][0],
            "source": score["source_correct"], "baseline": score["baseline_correct"],
            "source_losses": score["source_losses"], "baseline_bytes": first["baseline"]["size_bytes"],
            "added_bytes": first["pair"]["tensor_bytes_added"], "pairs": rows,
            "target": {name: estimate(v, samples, d) for name, (v, d) in changes[key].items()},
        }
    # Descriptive follow-up. These items were selected using the reference outcome.
    reference_fixes = [REPLICATION_PROBLEMS[i][0] for i in np.flatnonzero(changes["small-pure"]["gain"][0] == 1)]
    for key, cell in cells.items():
        cell["reference_fixes_already_correct"] = len(baseline_successes[key].intersection(reference_fixes))
    for before, after in (("small-pure", "small-mixed"), ("large-pure", "large-mixed"),
                          ("small-pure", "large-pure"), ("small-mixed", "large-mixed")):
        comparisons[f"{after} minus {before}"] = {
            name: estimate(v - changes[before][name][0], samples, divisor)
            for name, (v, divisor) in changes[after].items()}
    return {"suite": REPLICATION_SUITE, "resamples": RESAMPLES, "seed": SEED,
            "reference_fixes": reference_fixes,
            "conditions": cells, "paired_differences": comparisons}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, default=PILOT, help="directory containing replication/ and transfer/")
    parser.add_argument("--check", action="store_true", help="compare against the published summary")
    args = parser.parse_args()
    summary = summarize(args.pilot)
    if args.check:
        if summary != load_report(args.pilot / "transfer" / "summary.json"):
            raise SystemExit("Transfer summary differs from the underlying reports")
        print("Verified all 16 matched pair reports and the transfer summary")
    else:
        print(json.dumps(summary, indent=2, allow_nan=False))

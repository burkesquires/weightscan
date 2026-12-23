"""Pair arithmetic outcomes by question and compare validated checkpoint tensors by name."""
from __future__ import annotations

from collections import Counter
import json
from math import sqrt

import numpy as np

from .analysis import read_chunks
from .arithmetic import expression


def paired_cases(before, after):
    """Count regressions even when other cases improve by the same amount."""
    previous = {case["id"]: case for case in before["cases"]}
    rows, by_operation = [], {}
    for case in after["cases"]:
        prior = previous[case["id"]]
        old, new = prior["answer_correct"], case["answer_correct"]
        outcome = {(True, False): "regressed", (False, True): "improved",
                   (True, True): "both_correct", (False, False): "both_wrong"}[old, new]
        row = {"id": case["id"], "question": expression(case), "expected": case["expected"],
               "before": prior["answer"], "after": case["answer"], "outcome": outcome,
               "steps": [prior["steps_status"], case["steps_status"]],
               "calculator": [prior["calculator_status"], case["calculator_status"]],
               "issues_before": prior["issues"], "issues_after": case["issues"]}
        rows.append(row)
        group = by_operation.setdefault(case["operation"], {
            "total": 0, "before_correct": 0, "after_correct": 0, "improved": 0, "regressed": 0})
        group["total"] += 1
        group["before_correct"] += old
        group["after_correct"] += new
        if outcome in ("improved", "regressed"):
            group[outcome] += 1
    counts = Counter(r["outcome"] for r in rows)
    return {
        "total": len(rows), "before_correct": before["summary"]["correct_answers"],
        "after_correct": after["summary"]["correct_answers"],
        "improved": counts["improved"], "regressed": counts["regressed"],
        "both_correct": counts["both_correct"], "both_wrong": counts["both_wrong"],
        "changed_answers": sum(r["before"] != r["after"] for r in rows),
        "by_operation": by_operation, "cases": rows,
    }


# Physical storage of one block. Keep the parser's existing public dtype names.
_QUANTS = {"GGML_TYPE_2": "Q4_0", "GGML_TYPE_8": "Q8_0"}
_FLOATS = {"F16": "<f2", "F32": "<f4", "F64": "<f8"}


def _values(dtype, raw):
    if dtype in _FLOATS:
        return np.frombuffer(raw, dtype=_FLOATS[dtype]).astype(np.float64)
    if dtype == "BF16":
        bits = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
        return bits.view(np.float32).astype(np.float64)

    # GGML stores a little-endian FP16 scale, then 32 quantized values.
    # For Q4_0, low nibbles encode positions 0..15, high nibbles 16..31.
    blocks = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 18 if dtype == "GGML_TYPE_2" else 34)
    scales = blocks[:, :2].view("<f2").astype(np.float64)
    codes = blocks[:, 2:]
    if dtype == "GGML_TYPE_2":
        codes = np.concatenate([codes & 15, codes >> 4], axis=1).astype(np.int8) - 8
    else:
        codes = codes.view(np.int8)
    return (scales * codes).ravel()


def _comparable(dtype):
    return dtype in _FLOATS or dtype == "BF16" or dtype in _QUANTS


def _block_bytes(tensor):
    return tensor.itemsize * 32 if tensor.itemsize else tensor.nbytes // (tensor.numel // 32)


def measure_tensor(a, b, chunk_bytes, budget, axes_known):
    """Compare raw storage and, where possible, corresponding decoded elements."""
    comparable = axes_known and _comparable(a.dtype) and _comparable(b.dtype)
    unavailable = "unsupported" if axes_known else "axis_mapping_unknown"
    same_layout = a.dtype == b.dtype
    if not comparable and not same_layout:
        return False, {"status": unavailable}
    if comparable:
        # Cap expansion of packed inputs and align both iterators to the same element count.
        wa, wb = _block_bytes(a), _block_bytes(b)
        blocks = max(1, min(8192, chunk_bytes // max(wa, wb)))
        size_a, size_b = blocks * wa, blocks * wb
    else:
        size_a = size_b = chunk_bytes
    identical = same_layout
    squared_error = squared_reference = peak = 0.0
    changed = 0
    status = "measured" if comparable else unavailable
    with np.errstate(invalid="ignore", over="ignore"):
        for x, y in zip(read_chunks(a, size_a, budget), read_chunks(b, size_b, budget)):
            identical = identical and x == y
            if status != "measured":
                continue
            baseline, candidate = _values(a.dtype, x), _values(b.dtype, y)
            delta = candidate - baseline
            if not np.isfinite(delta).all():
                status = "nonfinite_or_overflow"
                continue
            squared_error += float(np.sum(delta * delta))
            squared_reference += float(np.sum(baseline * baseline))
            changed += int(np.count_nonzero(delta))
            peak = max(peak, float(np.max(np.abs(delta))))
    if status != "measured":
        return identical, {"status": status}
    if not a.numel:
        return identical, {"status": "empty"}
    if not np.isfinite(squared_reference + squared_error) or (changed and not squared_error):
        return identical, {"status": "nonfinite_or_overflow"}
    relative = sqrt(squared_error) / sqrt(squared_reference) if squared_reference else None
    return identical, {"status": "measured", "elements": a.numel, "changed_elements": changed,
                       "max_absolute_error": peak, "rmse": sqrt(squared_error / a.numel),
                       "relative_l2": relative if relative is None or np.isfinite(relative) else None}


def tensor_layout(t):
    if t is None:
        return None
    return {"dtype": _QUANTS.get(t.dtype, t.dtype), "shape": list(t.shape), "nbytes": t.nbytes}


def tensor_changes(before, after, chunk_bytes, budget):
    left = {t.name: t for t in before.tensors}
    right = {t.name: t for t in after.tensors}
    rows = []
    unchanged = 0
    for name in sorted(left.keys() | right.keys()):
        budget.consume()
        a, b = left.get(name), right.get(name)
        metrics = {"status": "not_aligned"}
        if a is None:
            change = "added"
        elif b is None:
            change = "removed"
        elif a.shape != b.shape:
            change = "reshaped"
        else:
            # GGUF records fastest-changing dimension first, safetensors last.
            # Even a square shape cannot establish that the axes correspond.
            axes_known = before.format == after.format or len(a.shape) < 2
            identical, metrics = measure_tensor(a, b, chunk_bytes, budget, axes_known)
            if identical:
                unchanged += 1
                continue
            change = "retyped" if a.dtype != b.dtype else "modified"
        rows.append({"name": name, "change": change, "before": tensor_layout(a), "after": tensor_layout(b),
                     "numeric": metrics})
    return {
        "before_count": len(left), "after_count": len(right), "unchanged": unchanged,
        "changed": len(rows), "changes": rows,
        "measured_changes": sum(r["numeric"]["status"] == "measured" for r in rows),
        "metadata_matches": before.metadata == after.metadata,
        "before_bytes": sum(t.nbytes for t in left.values()),
        "after_bytes": sum(t.nbytes for t in right.values()),
    }


def compare(before, after, require_calculator):
    """Compare validated audits without treating pre-existing wrong answers as regressions."""
    if before["suite"] != after["suite"]:
        raise ValueError("Run suites differ")
    if before["protocol"] != after["protocol"]:
        raise ValueError("Run protocols differ. Check runtime, prompt, decoding and tools")
    paired = paired_cases(before, after)
    reasons = []
    if paired["regressed"]:
        reasons.append("answer_regression")
    if any(issue != "wrong_answer" for c in paired["cases"] for issue in c["issues_after"]):
        reasons.append("candidate_evidence_issue")
    if require_calculator and any(c["calculator"][0] != "consistent" for c in paired["cases"]):
        reasons.append("baseline_calculator_required")
    partial = any(a["analysis_status"] != "complete" for a in (before, after))
    if partial:
        reasons.append("unsupported_derivation")
    return {
        "analysis_status": "partial" if partial else "complete",
        "protocol_status": "matched" if before["protocol"] else "unrecorded",
        "protocol": before["protocol"], "suite": before["suite"],
        "require_calculator": require_calculator, "execution_verified": False,
        "arithmetic": paired,
        "decision": {"exit_code": 2 if partial else int(bool(reasons)),
                     "reasons": reasons or ["no_regressions"]},
    }


def print_comparison(report):
    if report["errors"]:
        error = report["errors"][0]
        print(f"Comparison failed during {error['phase']}  {json.dumps(error['message'])}")
        return
    scores = report["arithmetic"]
    tensors = report["tensors"]
    print(f"Recorded accuracy  {scores['before_correct']}/{scores['total']} -> "
          f"{scores['after_correct']}/{scores['total']}  |  {scores['regressed']} regressions, "
          f"{scores['improved']} improvements, {scores['changed_answers']} answers changed")
    for op, group in scores["by_operation"].items():
        print(f"  {op:10} {group['before_correct']}/{group['total']} -> "
              f"{group['after_correct']}/{group['total']}")
    for case in scores["cases"]:
        if (case["outcome"] in ("regressed", "improved")
                or any(i != "wrong_answer" for i in case["issues_after"] + case["issues_before"])):
            print(f"  {case['question']}  {case['before']} -> {case['after']}  "
                  f"(expected {case['expected']}, {case['outcome']})")
            for side in ("before", "after"):
                issues = [i for i in case[f"issues_{side}"] if i != "wrong_answer"]
                if issues:
                    print(f"    {side}  {', '.join(issues)}")
    print(f"Tensors  {tensors['changed']} changed, {tensors['unchanged']} unchanged, "
          f"{tensors['measured_changes']} changes measured numerically")
    rows = sorted(tensors["changes"], key=lambda row: row["numeric"].get("relative_l2") or 0,
                  reverse=True)
    for row in rows[:10]:
        layouts = [row[key]["dtype"] if row[key] else "absent" for key in ("before", "after")]
        metric = row["numeric"]
        detail = f"RMSE {metric['rmse']:.5g}" if "rmse" in metric else metric["status"]
        if metric.get("relative_l2") is not None:
            detail += f", relative L2 {metric['relative_l2']:.2%}"
        print(f"  {json.dumps(row['name'])}  {' -> '.join(layouts)}  {row['change']}  {detail}")
    if len(rows) > 10:
        print(f"  Use --json for all {len(rows)} changes.")
    print(f"Protocol {report['protocol_status']}. Recorded outcomes cannot establish causation.")
    decision = report["decision"]
    print(f"Comparison [exit {decision['exit_code']}] " + ", ".join(decision["reasons"]))

"""Offline single and paired tensor restorations with matched direct-answer runs."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json

from . import arithmetic
from .analysis import hash_file, read_chunks, stat_identity
from .comparison import measure_tensor, tensor_layout
from .formats import TensorRef, parse_file


@dataclass
class Checkpoint:
    info: dict
    protocol: dict
    tensors: dict
    fingerprints: dict
    metadata: str
    settings: dict
    cases: dict


def _record(path, reference=None):
    run, checksum = arithmetic.read_run(path)
    protocol = run.get("protocol")
    if (not protocol or protocol["tools"] != "disabled"
            or any(c["steps"] or c["calculator"] is not None for c in run["cases"])):
        raise ValueError("Expected direct answers with a paired protocol and tools disabled")
    if reference and (run["suite"] != reference["suite"] or protocol != reference["protocol"]):
        raise ValueError(f"Suite or protocol mismatch in {path.name!r}")
    return run, checksum


def _fingerprint(tensor, chunk_bytes, budget):
    digest = hashlib.sha256()
    for chunk in read_chunks(tensor, chunk_bytes, budget):
        digest.update(chunk)
    return digest.hexdigest()


def _checkpoint(path, record, reference, chunk_bytes, max_header_bytes, budget):
    run, checksum = _record(record, reference)
    if not path.is_file():
        raise ValueError("Expected a local checkpoint file")
    identity = stat_identity(path)
    parsed = parse_file(path, max_header_bytes)
    digest = hash_file(path, chunk_bytes, budget)
    result = arithmetic.audit(run, digest)
    if not result["model_hash_matches"]:
        raise ValueError(f"Record SHA-256 does not match {path.name!r}")
    tensors = {t.name: t for t in parsed.tensors}
    fingerprints = {name: (t.dtype, t.shape, t.nbytes, _fingerprint(t, chunk_bytes, budget))
                    for name, t in tensors.items()}
    # Compare the GGUF prefix including version and typed metadata. The tensor
    # directory that follows can have new offsets when a matrix grows.
    if parsed.format == "gguf":
        prefix = TensorRef("", "U8", (parsed.gguf_metadata_end,), 0, parsed.gguf_metadata_end, path)
        metadata = _fingerprint(prefix, chunk_bytes, budget)
    else:
        metadata = json.dumps(parsed.metadata, sort_keys=True)
    settings = dict(parsed.metadata)
    if parsed.format == "gguf":
        for key in ("general.file_type", "general.quantization_version"):
            settings.pop(key, None)
    if identity != stat_identity(path):
        raise ValueError("Checkpoint changed during inspection")
    info = {"model_sha256": digest, "record_sha256": checksum,
            "size_bytes": identity[2], "format": parsed.format, "tensor_count": len(tensors)}
    return Checkpoint(info, {"suite": run["suite"], "protocol": run["protocol"]},
                      tensors, fingerprints, metadata, settings,
                      {c["id"]: c for c in result["cases"]})


def _differences(a, b):
    if (a.info["format"] != b.info["format"] or a.tensors.keys() != b.tensors.keys()
            or any(t.shape != b.tensors[k].shape for k, t in a.tensors.items())):
        raise ValueError("Checkpoint formats, tensor names and shapes must match")
    return {k for k in a.tensors if a.fingerprints[k] != b.fingerprints[k]}


def _scores(source, base, variant, keys):
    recovered, gained, lost, changed_wrong = [], [], [], []
    source_correct = base_correct = at_risk = 0
    for key in keys:
        s, b, v = source[key], base[key], variant[key]
        source_correct += s["answer_correct"]
        base_correct += b["answer_correct"]
        at_risk += s["answer_correct"] and not b["answer_correct"]
        if b["answer"] == v["answer"]:
            continue
        if b["answer_correct"]:
            lost.append(key)
        elif v["answer_correct"]:
            (recovered if s["answer_correct"] else gained).append(key)
        else:
            changed_wrong.append(key)
    delta = len(recovered) + len(gained) - len(lost)
    return {"total": len(keys), "source_correct": source_correct, "baseline_correct": base_correct,
            "variant_correct": base_correct + delta, "net_correct": delta,
            "source_losses": at_risk, "recovered": recovered, "other_gains": gained,
            "lost": lost, "wrong_to_wrong": changed_wrong,
            "changed_answers": len(recovered) + len(gained) + len(lost) + len(changed_wrong)}


def _groups(suite):
    problems = arithmetic.SUITES[suite]
    groups = {"all": [k for k, _, _ in problems]}
    if suite == arithmetic.CONTROL_SUITE:
        groups["original"] = [k for k, _, _ in arithmetic.PAIRED_PROBLEMS]
        groups["easy"] = [k for k, _, _ in arithmetic.CONTROLS]
    elif suite == arithmetic.HOLDOUT_SUITE:
        for label in ("add", "carry"):
            groups[f"holdout_{label}"] = [k for k, _, _ in problems if k.startswith(f"holdout-{label}-")]
    elif suite in (arithmetic.CALIBRATION_SUITE, arithmetic.CHALLENGE_SUITE):
        for key, _, _ in problems:
            prefix, band, _ = key.split("-")
            groups.setdefault(f"{prefix}_{band}", []).append(key)
    elif suite in (arithmetic.INTERACTION_SUITE, arithmetic.REPLICATION_SUITE):
        prefix = "interaction" if suite == arithmetic.INTERACTION_SUITE else "replication"
        for label in ("plain", "carry", "long"):
            groups[f"{prefix}_{label}"] = [k for k, _, _ in problems if k.startswith(f"{prefix}-{label}-")]
    for op in dict.fromkeys(op for _, op, _ in problems):
        groups[op] = [k for k, operation, _ in problems if operation == op]
    return groups


def _repeat(path, checkpoint, label):
    if path is None:
        return None
    run, checksum = _record(path, checkpoint.protocol)
    if run["model_sha256"] != checkpoint.info["model_sha256"]:
        raise ValueError(f"{label} repeat record does not match checkpoint SHA-256")
    if any(c["answer"] != checkpoint.cases[c["id"]]["answer"] for c in run["cases"]):
        raise ValueError(f"{label} repeat answers differ. Resolve instability before mapping")
    return {"record_sha256": checksum, "answers_match": True}


def _interaction(first, second, joint, keys):
    """Compare the pair with the union of single gains and losses, per question."""
    def gains(scores):
        return set(scores["recovered"]) | set(scores["other_gains"])

    a, b, both = map(gains, (first, second, joint))
    x, y, lost = (set(scores["lost"]) for scores in (first, second, joint))
    events = {
        "shared_single_gains": a & b,
        "retained_single_gains": (a | b) & both,
        "lost_single_gains": (a | b) - both,
        "pair_only_gains": both - (a | b),
        "shared_single_losses": x & y,
        "avoided_single_losses": (x | y) - lost,
        "pair_only_losses": lost - (x | y),
    }
    return {
        "interaction_correct": joint["net_correct"] - first["net_correct"] - second["net_correct"],
        "vs_best_single": joint["variant_correct"] - max(first["variant_correct"], second["variant_correct"]),
        **{label: [k for k in keys if k in ids] for label, ids in events.items()},
    }


def sensitivity(source, baseline, variants, repeat_run, chunk_bytes, max_header_bytes, budget,
                *, pair=None, pair_repeat_run=None):
    """Validate the whole experiment before returning any scores."""
    if pair is not None and len(variants) != 2:
        raise ValueError("A pair requires exactly two single-tensor variants")
    if pair is None and pair_repeat_run is not None:
        raise ValueError("A pair repeat requires a paired checkpoint")
    identities = {}

    def load(pair, reference=None):
        path, record = pair
        identities.setdefault(path, stat_identity(path))
        return _checkpoint(path, record, reference, chunk_bytes, max_header_bytes, budget)

    src = load(source)
    reference = src.protocol
    base = load(baseline, reference)
    eligible = _differences(src, base)
    if not eligible or src.settings != base.settings:
        raise ValueError("Expected changed tensors and compatible source and baseline metadata")
    groups = _groups(reference["suite"])
    repeat = _repeat(repeat_run, base, "Baseline")

    def outcomes(trial):
        return {**trial.info,
                "scores": {group: _scores(src.cases, base.cases, trial.cases, keys)
                           for group, keys in groups.items()},
                "answers": [trial.cases[k]["answer"] for k in groups["all"]]}

    rows = {}
    for variant in variants:
        trial = load(variant, reference)
        changed = _differences(base, trial)
        if len(changed) != 1 or base.metadata != trial.metadata:
            raise ValueError(f"Expected exactly one changed tensor and identical metadata in {variant[0].name!r}")
        name = changed.pop()
        if name not in eligible or trial.fingerprints[name] != src.fingerprints[name]:
            raise ValueError(f"Tensor {name!r} does not exactly restore the source")
        if name in rows:
            raise ValueError(f"Duplicate restoration of {name!r}")
        a, b = src.tensors[name], base.tensors[name]
        _, numeric = measure_tensor(a, b, chunk_bytes, budget, axes_known=True)
        rows[name] = {
            **outcomes(trial), "source_tensor": tensor_layout(a), "baseline_tensor": tensor_layout(b),
            "restored_tensor_sha256": src.fingerprints[name][-1],
            "baseline_tensor_sha256": base.fingerprints[name][-1],
            "tensor_bytes_added": a.nbytes - b.nbytes, "source_to_baseline": numeric,
        }
    if not rows:
        raise ValueError("Provide at least one restoration")
    extra = {}
    if pair is not None:
        joint = load(pair, reference)
        if _differences(base, joint) != rows.keys() or base.metadata != joint.metadata:
            raise ValueError("Pair must change exactly the two single targets and preserve baseline metadata")
        if any(joint.fingerprints[k] != src.fingerprints[k] for k in rows):
            raise ValueError("Both paired tensors must exactly restore their source bytes and storage")
        result = outcomes(joint)
        first, second = rows.values()
        result.update(tensors=sorted(rows), repeat=_repeat(pair_repeat_run, joint, "Pair"),
                      tensor_bytes_added=sum(row["tensor_bytes_added"] for row in rows.values()),
                      interactions={
                          group: _interaction(first["scores"][group], second["scores"][group],
                                              result["scores"][group], keys)
                          for group, keys in groups.items()})
        extra["pair"] = result
    if any(identity != stat_identity(path) for path, identity in identities.items()):
        raise ValueError("A checkpoint changed during mapping")
    budget.consume()
    return {**reference, "source": src.info, "baseline": base.info, "baseline_repeat": repeat,
            "changed_tensors": len(eligible), "tested_tensors": len(rows),
            "cases": [{"id": k, "question": arithmetic.expression(src.cases[k]),
                       "expected": src.cases[k]["expected"], "source": src.cases[k]["answer"],
                       "baseline": base.cases[k]["answer"]} for k in groups["all"]],
            "variants": dict(sorted(rows.items())), **extra}

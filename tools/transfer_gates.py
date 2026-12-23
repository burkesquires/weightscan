"""Record and verify a transfer study one pair at a time, keeping only evidence."""
import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from record_llama_math import digest, run_model
from replicate_gates import STARTS, SOURCE
from sweep_llama_math import convert
from weightscan.arithmetic import CHALLENGE_SUITE, REPLICATION_SUITE, read_run
from weightscan.formats import parse_gguf


SOURCES = {"0.5B": SOURCE, "1.5B": "fc89e330deb3fd8fa560f1c0f35a1e2b8da96d59e13445559ed190307a6f5649"}


def write_record(path, record):
    with path.open("x", encoding="utf-8", newline="\n") as f:
        print(json.dumps(record, indent=2, allow_nan=False), file=f)
    return path


def run_study(source, folder, quantizer, server, recipe, source_record=None, *,
              suite=REPLICATION_SUITE, all_gates=False):
    started = time.monotonic()
    source_sha = digest(source)
    size = next((k for k, v in SOURCES.items() if v == source_sha), None)
    if not size:
        raise ValueError("Expected a pinned Qwen2.5-Instruct FP16 source")
    if suite == CHALLENGE_SUITE and size != "1.5B":
        raise ValueError("The challenge study requires the 1.5B checkpoint")
    folder.mkdir(mode=0o700)
    records = folder / "records"
    records.mkdir()

    def announce(message):
        print(f"{time.monotonic() - started:.1f}s  {size}  {recipe}  {message}", flush=True)

    def record(path, label):
        run = run_model(path, server, suite=suite)
        result = write_record(records / f"{label}.json", run)
        announce(label)
        return result

    def build(directory, label, *names):
        path = directory / f"{label}.gguf"
        convert(quantizer, source, path, *names, recipe=recipe)
        if {t.name for t in parse_gguf(path).tensors if t.dtype == "F16"} != set(names):
            raise ValueError(f"Invalid matrix selection for {label}")
        return path

    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        base = build(Path(tmp), "baseline")
        parsed = parse_gguf(base)
        targets = {f"blk.{n}.ffn_gate.weight" for i in STARTS for n in (i, i + 11)}
        gates = [t for t in parsed.tensors if t.name in targets]
        if len(gates) != 8 or len({(t.shape, t.dtype, t.nbytes) for t in gates}) != 1:
            raise ValueError("Controls must have matching gate storage")
        meta = {"size": size, "recipe": recipe, "blocks": parsed.metadata["qwen2.block_count"],
                "quantizer_sha256": digest(quantizer), "server_sha256": digest(server),
                "source_sha256": source_sha, "baseline_sha256": digest(base),
                "storage_counts": dict(sorted(Counter(t.dtype for t in parsed.tensors).items()))}
        write_record(folder / "conversion.json", meta)
        announce(f"Baseline gates {gates[0].dtype} {gates[0].shape}")
        baseline_run = record(base, "baseline")
        if source_record:
            run, _ = read_run(source_record)
            baseline, _ = read_run(baseline_run)
            if (run["model_sha256"] != source_sha or run.get("suite") != suite
                    or run["protocol"] != baseline["protocol"]):
                raise ValueError("Reused FP16 record differs in source, suite or protocol")
            original = write_record(records / "source.json", run)
            announce("Reused source record")
        else:
            original = record(source, "source")
        repeat = record(base, "baseline-repeat")
        if baseline_run.read_bytes() != repeat.read_bytes():
            raise ValueError("Unstable baseline")

        def verify(label, singles, pair=None):
            command = [sys.executable, "-B", "-m", "weightscan", "map-sensitivity", source, base,
                       "--source-run", original, "--baseline-run", baseline_run, "--repeat-run", repeat]
            for model, run in singles:
                command.extend(["--variant", model, run])
            if pair:
                joint, joint_run, joint_repeat = pair
                command.extend(["--pair", joint, joint_run, "--pair-repeat-run", joint_repeat])
            result = subprocess.run([*command, "--json"], stdout=subprocess.PIPE,
                                    check=True, cwd=Path(__file__).resolve().parent.parent)
            with (folder / f"{label}-report.json").open("xb") as out:
                out.write(result.stdout)
            announce(f"Verified {label}")

        for start in STARTS:
            label = f"pair-{start}-{start+11}"
            names = [f"blk.{i}.ffn_gate.weight" for i in (start, start+11)]
            with tempfile.TemporaryDirectory(dir=tmp) as trial:
                singles = []
                for name in names:
                    path = build(Path(trial), name, name)
                    singles.append((path, record(path, name)))
                joint = build(Path(trial), label, *names)
                joint_run = record(joint, label)
                joint_repeat = record(joint, label + "-repeat")
                verify(label, singles, (joint, joint_run, joint_repeat))
        if all_gates:
            # Keep only one additional checkpoint on disk at a time.
            for block in range(meta["blocks"]):
                name = f"blk.{block}.ffn_gate.weight"
                if name in targets:
                    continue
                with tempfile.TemporaryDirectory(dir=tmp) as trial:
                    path = build(Path(trial), name, name)
                    verify(f"gate-{block}", [(path, record(path, name))])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path, help="new directory for reports and records")
    parser.add_argument("--recipe", choices=("Q4_0", "Q4_K_M"), required=True)
    parser.add_argument("--source-record", type=Path, help="reuse this model's matching FP16 run")
    parser.add_argument("--challenge", action="store_true", help="use the calibrated 1.5B challenge suite")
    parser.add_argument("--all-gates", action="store_true", help="also map every remaining individual gate")
    parser.add_argument("--quantizer", type=Path, required=True)
    parser.add_argument("--server", type=Path, required=True)
    args = parser.parse_args()
    run_study(args.source.resolve(), args.output.resolve(), args.quantizer.resolve(),
              args.server.resolve(), args.recipe, args.source_record,
              suite=CHALLENGE_SUITE if args.challenge else REPLICATION_SUITE, all_gates=args.all_gates)

"""Run the fixed Qwen gate comparison using trusted local llama.cpp binaries."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from record_llama_math import digest, run_model
from sweep_llama_math import convert
from weightscan.arithmetic import REPLICATION_SUITE


STARTS = (0, 2, 7, 12)
SOURCE = "8e0ae26000627ed62de0e78e41860af70094558b9d2913385c842a6aa06cf3fc"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--quantizer", required=True, type=Path)
    parser.add_argument("--server", required=True, type=Path)
    args = parser.parse_args()
    source, folder = args.source.resolve(), args.output.resolve()
    if digest(source) != SOURCE:
        parser.error("Expected the pinned pilot FP16 source")
    folder.mkdir(mode=0o700)
    print("Quantizer", digest(args.quantizer), flush=True)

    def record(path, name):
        record_path = folder / (name + ".json")
        run = run_model(path, args.server, suite=REPLICATION_SUITE)
        record_path.write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
        print(name, flush=True)
        return record_path

    def build(name, *targets):
        path = folder / (name + ".gguf")
        convert(args.quantizer.resolve(), source, path, *targets)
        return path, record(path, name)

    base, base_run = build("q4")
    trials = []
    for start in STARTS:
        names = [f"blk.{n}.ffn_gate.weight" for n in (start, start + 11)]
        command = []
        for name in names:
            command.extend(["--variant", *build(name, name)])
        label = f"pair-{start}-{start + 11}"
        joint, run = build(label, *names)
        command.extend(["--pair", joint, run, "--pair-repeat-run", record(joint, label + "-repeat")])
        trials.append((label, command))
    repeat = record(base, "repeat")
    original = record(source, "fp16")
    for label, command in trials:
        with (folder / (label + "-report.json")).open("x") as out:
            subprocess.run([sys.executable, "-B", "-m", "weightscan", "map-sensitivity",
                            source, base, "--source-run", original, "--baseline-run", base_run,
                            "--repeat-run", repeat, *command, "--json"], stdout=out, check=True,
                           cwd=Path(__file__).resolve().parent.parent)
        print(label, "verified", flush=True)


if __name__ == "__main__":
    main()

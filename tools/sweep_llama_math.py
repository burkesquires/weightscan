"""Reproduce the Qwen2.5 0.5B restoration study using trusted local binaries."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys

from record_llama_math import digest, run_model
from weightscan.arithmetic import CONTROL_SUITE
from weightscan.formats import parse_gguf


ROLES = ("attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down")


def convert(quantizer, source, dest, *targets, recipe="Q4_0"):
    if recipe not in ("Q4_0", "Q4_K_M"):
        raise ValueError("Expected Q4_0 or Q4_K_M")
    flags = ["--pure"] if recipe == "Q4_0" else []
    for target in targets:
        if target == "output.weight":
            flags += ["--leave-output-tensor"]
        elif target == "token_embd.weight":
            flags += ["--token-embedding-type", "f16"]
        else:
            flags += ["--tensor-type", f"^{re.escape(target)}$=f16"]
    subprocess.run([str(quantizer), *flags, str(source), str(dest), recipe, "4"],
                   check=True, stdout=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="trusted Qwen2.5 Instruct FP16 GGUF")
    parser.add_argument("output", type=Path, help="new directory for checkpoints and records")
    parser.add_argument("--quantizer", required=True, type=Path, help="path to llama-quantize")
    parser.add_argument("--server", type=Path, help="path to llama-server. Omit to only build checkpoints")
    parser.add_argument("--blocks", nargs="+", type=int, default=[0, 11, 22])
    parser.add_argument("--roles", nargs="+", choices=ROLES, default=ROLES,
                        help="limit the sweep to these matrix types and omit the two global matrices")
    parser.add_argument("--pair", action="store_true",
                        help="with two selected matrices, also restore both together as pair.gguf")
    args = parser.parse_args()
    source = args.source.resolve()
    targets = ["token_embd.weight", "output.weight"] if args.roles == ROLES else []
    targets.extend(f"blk.{block}.{role}.weight" for block in args.blocks for role in args.roles)
    if args.pair and len(targets) != 2:
        parser.error("--pair requires exactly two matrices selected with --blocks and --roles")
    parsed = parse_gguf(source)
    if (parsed.metadata.get("general.architecture") != "qwen2"
            or len(set(targets)) != len(targets)
            or set(targets) - {t.name for t in parsed.tensors if t.dtype == "F16"}):
        parser.error("Expected a Qwen2 source with all selected F16 matrices and distinct blocks")
    out = args.output.resolve()
    out.mkdir(mode=0o700)
    quantizer = args.quantizer.resolve()
    print(f"Quantizer SHA-256 {digest(quantizer)}", flush=True)

    def record(label, path):
        if args.server:
            run = run_model(path, args.server, suite=CONTROL_SUITE)
            with (out / f"{label}.json").open("x", encoding="utf-8") as stream:
                print(json.dumps(run, indent=2), file=stream)
        print(label, flush=True)

    baseline = out / "q4.gguf"
    convert(quantizer, source, baseline)
    record("q4", baseline)
    trials = {target: [target] for target in targets}
    if args.pair:
        trials["pair"] = targets
    for label, selected in trials.items():
        path = out / f"{label}.gguf"
        convert(quantizer, source, path, *selected)
        if {t.name for t in parse_gguf(path).tensors if t.dtype == "F16"} != set(selected):
            raise ValueError(f"Unexpected F16 matrix selection for {label}")
        record(label, path)
    record("repeat", baseline)
    record("fp16", source)


if __name__ == "__main__":
    main()

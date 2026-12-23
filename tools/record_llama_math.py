"""Optional research harness. Explicitly runs a trusted GGUF with a local llama-server."""
import argparse
import hashlib
import http.client
import json
from pathlib import Path
import re
import socket
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from weightscan.arithmetic import (CONTROL_SUITE, HOLDOUT_SUITE, INTERACTION_SUITE,
                                   REPLICATION_SUITE, SUITE, expression, template)
from weightscan.formats import parse_gguf
from weightscan.difficulty import CALIBRATION_SUITE, CHALLENGE_SUITE


PROMPT = ("<|im_start|>system\nAnswer with just the nonnegative integer, no commas or explanation."
          "<|im_end|>\n<|im_start|>user\nWhat is {question}?<|im_end|>\n<|im_start|>assistant\n")
OPTIONS = {"temperature": 0, "seed": 42, "cache_prompt": False, "n_predict": 20,
           "grammar": "root ::= [0-9]{1,18}"}
FLAGS = ["--offline", "--no-webui", "--no-agent", "--no-jinja", "--no-cache-prompt",
         "--no-warmup", "--parallel", "1", "--ctx-size", "512", "--threads", "4",
         "--device", "none", "--gpu-layers", "0"]


def request(endpoint, route, payload=None):
    conn = http.client.HTTPConnection("localhost")
    try:
        conn.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        conn.sock.settimeout(60)
        conn.sock.connect(str(endpoint))
        body = None if payload is None else json.dumps(payload)
        conn.request("GET" if body is None else "POST", route, body, {"Content-Type": "application/json"})
        response = conn.getresponse()
        data = response.read(1 << 20)
        if response.status == 503:
            return None
        if response.status != 200:
            raise RuntimeError(f"llama-server returned HTTP {response.status}")
        return json.loads(data)
    finally:
        conn.close()


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            checksum.update(block)
    return checksum.hexdigest()


def record(endpoint, model, sha, server, suite=SUITE):
    props = request(endpoint, "/props")
    if Path(props["model_path"]).resolve() != model:
        raise RuntimeError("Unexpected loaded checkpoint")
    run = template(sha, {
        "runtime": f"llama-server {props['build_info']} sha256={digest(server)} " + " ".join(FLAGS),
        "prompt_template": PROMPT,
        "decoding": json.dumps(OPTIONS, sort_keys=True),
        "tools": "disabled",
    }, suite=suite)
    for index, case in enumerate(run["cases"], 1):
        prompt = PROMPT.replace("{question}", expression(case))
        result = request(endpoint, "/completion", dict(OPTIONS, prompt=prompt))
        if (result["stop_type"] != "eos" or result.get("truncated")
                or not re.fullmatch("[0-9]{1,18}", result["content"])):
            raise RuntimeError(f"Incomplete integer response for {case['id']}")
        case["answer"] = int(result["content"])
        if index % 10 == 0:
            print(f"{index}/{len(run['cases'])} answers", file=sys.stderr)
    if digest(model) != sha:
        raise RuntimeError("Checkpoint changed during recording")
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="Qwen2.5 Instruct GGUF")
    parser.add_argument("--server", type=Path, required=True, help="path to a trusted llama-server binary")
    choices = parser.add_mutually_exclusive_group()
    choices.add_argument("--difficulty", dest="suite", action="store_const", const=CALIBRATION_SUITE,
                         help="use the 120 questions for selecting difficulty bands")
    choices.add_argument("--challenge", dest="suite", action="store_const", const=CHALLENGE_SUITE,
                         help="use the separate 120-question calibrated evaluation")
    choices.add_argument("--controls", dest="suite", action="store_const", const=CONTROL_SUITE,
                         help="append the 30 easier calibration questions")
    choices.add_argument("--holdout", dest="suite", action="store_const", const=HOLDOUT_SUITE,
                         help="use 60 separate addition and multiplication questions")
    choices.add_argument("--interaction", dest="suite", action="store_const", const=INTERACTION_SUITE,
                         help="use the 120-question interaction validation set")
    choices.add_argument("--replication", dest="suite", action="store_const", const=REPLICATION_SUITE,
                         help="use the 120-question matched-control replication set")
    args = parser.parse_args()
    run = run_model(args.model, args.server, args.suite or SUITE)
    print(json.dumps(run, indent=2))


def run_model(model, server, suite=SUITE):
    model, server = model.resolve(), server.resolve()
    if parse_gguf(model).metadata.get("general.architecture") != "qwen2":
        raise ValueError("This example uses Qwen2 ChatML prompts")
    sha = digest(model)
    with tempfile.TemporaryDirectory(prefix="wsm-", dir="/tmp") as directory:
        endpoint = Path(directory) / "run.sock"
        command = [str(server), "--model", str(model), "--host", str(endpoint), *FLAGS]
        with subprocess.Popen(command, stdout=sys.stderr, stderr=sys.stderr) as process:
            try:
                deadline = time.monotonic() + 90
                while time.monotonic() < deadline:
                    if process.poll() is not None:
                        raise RuntimeError("llama-server exited before loading")
                    try:
                        if request(endpoint, "/health") is not None:
                            break
                    except (FileNotFoundError, ConnectionRefusedError):
                        pass
                    time.sleep(.2)
                else:
                    raise RuntimeError("Timed out loading checkpoint")
                return record(endpoint, model, sha, server, suite)
            finally:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()


if __name__ == "__main__":
    main()

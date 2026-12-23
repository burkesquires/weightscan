"""Run two synthetic arithmetic records against a tiny, temporary safetensors file."""
import json
from pathlib import Path
import struct
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from weightscan.arithmetic import template
from weightscan.cli import main


def demo():
    import hashlib

    with tempfile.TemporaryDirectory(prefix="weightscan-math-") as directory:
        model = Path(directory) / "control.safetensors"
        header = b'{"demo":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}'
        header += b" " * (-len(header) % 8)
        model.write_bytes(struct.pack("<Q", len(header)) + header + bytes(4))

        record = Path(directory) / "example.json"
        run = template(hashlib.sha256(model.read_bytes()).hexdigest())
        answers = {"add": 95, "carry": 10000, "product": 129024,
                   "long-product": 83810205, "root": 47, "long-root": 12345}
        cases = {case["id"]: case for case in run["cases"]}
        for key, case in cases.items():
            case["answer"] = answers[key]
        cases["root"]["steps"] = [
            {"operation": "multiply", "operands": [47, 47], "result": 2209},
        ]
        cases["product"]["steps"] = [
            {"operation": "multiply", "operands": [500, 252], "result": 126000},
            {"operation": "multiply", "operands": [12, 252], "result": 3024},
            {"operation": "add", "operands": [126000, 3024], "result": 129024},
        ]
        print("Synthetic demonstration. No model or calculator was run.")
        for operands, expected_exit in (([504, 256], 1), ([512, 252], 0)):
            print(f"\nRecorded calculator inputs  {operands}")
            cases["product"]["calculator"] = {
                "operation": "multiply", "operands": operands, "result": 129024,
            }
            record.write_text(json.dumps(run), encoding="utf-8")
            code = main(["audit-math", str(model), str(record)])
            if code != expected_exit:
                raise SystemExit(f"Expected exit {expected_exit}, received {code}")


if __name__ == "__main__":
    demo()

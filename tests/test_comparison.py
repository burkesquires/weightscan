"""End-to-end paired outcome, provenance, and quantization controls."""
import contextlib
import hashlib
import io
import json
import math
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

from tests.test_regressions import info, write_gguf, write_st
from weightscan.arithmetic import template
from weightscan.cli import main


class PairedTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.a = write_st(root / "before", {"x": info()}, struct.pack("<f", 1.0))
        self.b = write_st(root / "after", {"x": info()}, struct.pack("<f", 1.25))
        self.records = [root / "a.json", root / "b.json"]
        self.protocol = dict(runtime="test 1", prompt_template="Compute {question}",
                             decoding="greedy", tools="disabled")

    def runs(self, expanded=False):
        runs = []
        for model in (self.a, self.b):
            run = template(hashlib.sha256(model.read_bytes()).hexdigest(),
                           self.protocol.copy() if expanded else None)
            for case in run["cases"]:
                args = case["operands"]
                case["answer"] = {"multiply": math.prod, "add": sum,
                                  "sqrt": lambda x: math.isqrt(x[0])}[case["operation"]](args)
            runs.append(run)
        return runs

    def compare(self, runs, expected=0, *args):
        for path, run in zip(self.records, runs):
            path.write_text(json.dumps(run), encoding="utf-8")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            result = main(["compare-math", str(self.a), str(self.b), "--before-run", str(self.records[0]),
                           "--after-run", str(self.records[1]), "--json", *args])
        self.assertEqual(result, expected, out.getvalue()[:600])
        data = json.loads(out.getvalue())
        self.assertEqual(data["decision"]["exit_code"], expected)
        return data

    def test_swapped_successes_are_not_hidden_by_a_flat_score(self):
        old, new = self.runs(True)
        old["cases"][0]["answer"] = 0
        new["cases"][1]["answer"] = 0
        new["cases"].reverse()
        report = self.compare([old, new], 1)
        scores = report["arithmetic"]
        self.assertEqual(report["protocol_status"], "matched")
        self.assertEqual(scores["before_correct"], 59)
        self.assertEqual(scores["after_correct"], 59)
        self.assertEqual((scores["improved"], scores["regressed"]), (1, 1))
        self.assertEqual(scores["by_operation"]["add"]["regressed"], 1)
        self.assertEqual(report["tensors"]["changes"][0]["numeric"]["rmse"], .25)
        self.assertFalse(report["execution_verified"])

    def test_wrong_to_different_wrong_and_legacy_records(self):
        runs = self.runs()
        for index, run in enumerate(runs):
            run["cases"][0]["answer"] = index
        report = self.compare(runs)
        self.assertEqual(report["protocol_status"], "unrecorded")
        self.assertEqual(report["arithmetic"]["changed_answers"], 1)
        self.assertEqual(report["arithmetic"]["both_wrong"], 1)
        self.assertEqual(report["arithmetic"]["regressed"], 0)

    def test_digest_protocol_and_coverage_fail_closed(self):
        for kind in ("wrong_model", "wrong_runtime", "missing", "mixed_suite", "duplicate"):
            with self.subTest(kind=kind):
                old, new = self.runs(True)
                if kind == "wrong_model":
                    new["model_sha256"] = old["model_sha256"]
                elif kind == "wrong_runtime":
                    new["protocol"]["runtime"] = "different"
                elif kind == "missing":
                    new["cases"].pop()
                elif kind == "mixed_suite":
                    old = self.runs()[0]
                else:
                    new["cases"][1] = new["cases"][0]
                report = self.compare([old, new], 2)
                self.assertTrue(report["errors"])
                self.assertNotIn("arithmetic", report)

    def test_calculator_evidence_matters_even_with_all_answers_correct(self):
        runs = self.runs()
        self.compare(runs, 1, "--require-calculator")
        runs[1]["cases"][2]["calculator"] = {
            "operation": "multiply", "operands": [504, 256], "result": 129024}
        report = self.compare(runs, 1)
        self.assertEqual(report["arithmetic"]["regressed"], 0)
        self.assertIn("candidate_evidence_issue", report["decision"]["reasons"])

    def test_known_q4_and_q8_blocks_across_chunk_boundaries(self):
        # Low nibbles hold the first sixteen codes and high nibbles the second.
        values = list(range(-8, 8)) + list(range(7, -9, -1))
        packed = bytes((15-i) * 16 + i for i in range(16))
        q4 = struct.pack("<e", -.5) + packed
        q8 = struct.pack("<e32b", -.5, *values)
        half = struct.pack("<32e", *[-.5 * x for x in values])
        for kind, raw in ((2, q4), (8, q8)):
            write_gguf(self.a, [("layer", (64,), 1, 0, half * 2)])
            write_gguf(self.b, [("layer", (64,), kind, 0, raw * 2)])
            report = self.compare(self.runs(), 0, "--chunk-bytes", "17")
            tensor = report["tensors"]["changes"][0]
            self.assertEqual(tensor["change"], "retyped")
            self.assertEqual(tensor["numeric"]["changed_elements"], 0)
            self.assertEqual(tensor["numeric"]["relative_l2"], 0.0)
            self.assertEqual(tensor["numeric"]["elements"], 64)
        write_gguf(self.b, [("layer", (64,), 8, 0, q8 + q8[:-1] + bytes([0]))])
        metrics = self.compare(self.runs())["tensors"]["changes"][0]["numeric"]
        self.assertEqual(metrics["changed_elements"], 1)
        self.assertEqual(metrics["rmse"], .5)
        self.assertEqual(metrics["max_absolute_error"], 4)

    def test_bfloat16_and_zero_reference(self):
        write_st(self.a, {"x": info()}, bytes(4))
        write_st(self.b, {"x": info("BF16", [1], [0, 2])}, bytes([128, 63]))
        metrics = self.compare(self.runs())["tensors"]["changes"][0]["numeric"]
        self.assertEqual(metrics["rmse"], 1)
        self.assertIsNone(metrics["relative_l2"])
        write_st(self.a, {"x": info()}, struct.pack("<f", math.nan))
        metrics = self.compare(self.runs())["tensors"]["changes"][0]["numeric"]
        self.assertEqual(metrics["status"], "nonfinite_or_overflow")
        self.assertNotIn("rmse", metrics)

    def test_added_removed_reshaped_and_opaque_bytes(self):
        write_st(self.a, {"x": info(), "removed": info(offsets=[4, 8])}, bytes(8))
        write_st(self.b, {"x": info(shape=[1, 1]), "added": info(offsets=[4, 8])}, bytes(8))
        rows = self.compare(self.runs())["tensors"]["changes"]
        self.assertEqual({r["change"] for r in rows}, {"added", "removed", "reshaped"})
        for path, value in ((self.a, 0), (self.b, 1)):
            write_gguf(path, [("layer", (256,), 12, 0, bytes([value]) * 144)])
        rows = self.compare(self.runs())["tensors"]["changes"]
        self.assertEqual(rows[0]["numeric"]["status"], "unsupported")
        self.assertEqual(rows[0]["change"], "modified")

    def test_budget_and_file_change_do_not_yield_scores(self):
        runs = self.runs()
        limit = self.a.stat().st_size + self.b.stat().st_size
        report = self.compare(runs, 2, "--max-bytes", str(limit))
        self.assertEqual(report["errors"][0]["code"], "resource_limit")
        with patch("weightscan.cli._stat_identity", side_effect=[(1, 1, 1)]*3 + [(1, 1, 2)]):
            report = self.compare(runs, 2)
        self.assertNotIn("arithmetic", report)

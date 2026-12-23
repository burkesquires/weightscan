"""Evidence behind scan, diff and verification outcomes."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from tests.test_regressions import info, write_st
from weightscan.cli import main


class DecisionTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.ref = write_st(self.root / "ref.safetensors", {"x": info()}, b"1234")
        self.candidate = self.root / "candidate.safetensors"
        self.digest = hashlib.sha256(self.ref.read_bytes()).hexdigest()

    def run_cli(self, *args):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code = main(list(map(str, args)))
        return code, output.getvalue()

    def decision(self, *args):
        code, output = self.run_cli(*args, "--json")
        report = json.loads(output)
        if isinstance(report, list):
            self.assertEqual(len(report), 1)
            report = report[0]
        self.assertEqual(report["decision"]["exit_code"], code)
        return code, report["decision"]["reasons"]

    def test_scan_with_and_without_expected_digest(self):
        code, reasons = self.decision("scan", self.ref)
        self.assertEqual(code, 0)
        self.assertIn("no_reference", reasons)
        self.assertIn("no_indicators", reasons)
        code, reasons = self.decision("scan", self.ref, "--expected-sha256", self.digest)
        self.assertEqual(code, 0)
        self.assertIn("expected_hash_match", reasons)
        self.assertNotIn("no_reference", reasons)

    def test_reference_policy_choices_on_identical_tensors(self):
        write_st(self.candidate, {"x": info(), "__metadata__": {"tag": "new"}}, b"1234")
        args = ("diff", self.ref, self.candidate)
        code, reasons = self.decision(*args)
        self.assertEqual(code, 1)
        self.assertIn("reference_hash_mismatch", reasons)
        code, reasons = self.decision(*args, "--integrity-policy", "tensors")
        self.assertEqual(code, 0)
        self.assertIn("reference_hash_mismatch", reasons)
        self.assertIn("tensor_match", reasons)
        code, reasons = self.decision(*args, "--exploratory")
        self.assertEqual(code, 0)
        self.assertIn("reference_difference_allowed", reasons)
        code, reasons = self.decision("scan", self.candidate, "--reference", self.ref,
                                      "--expected-sha256", self.digest, "--exploratory")
        self.assertEqual(code, 1)
        self.assertIn("reference_difference_allowed", reasons)
        self.assertIn("expected_hash_mismatch", reasons)

    def test_matching_reference_does_not_override_a_wrong_digest(self):
        code, output = self.run_cli("scan", self.ref, "--reference", self.ref, "--json",
                                    "--expected-sha256", "0" * 64, "--integrity-policy", "tensors",
                                    "--exploratory")
        result = json.loads(output)[0]
        self.assertEqual(code, 1)
        self.assertEqual(result["integrity_status"], "different")
        self.assertTrue(result["reference_matches"])
        self.assertFalse(result["expected_hash_matches"])
        reasons = result["decision"]["reasons"]
        self.assertIn("tensor_match", reasons)
        self.assertIn("expected_hash_mismatch", reasons)
        self.assertNotIn("reference_difference_allowed", reasons)

    def test_multi_file_failure_takes_precedence_over_indicators(self):
        raw = b"%PDF-1.7"
        write_st(self.candidate, {"x": info("U8", [len(raw)], [0, len(raw)])}, raw)
        code, output = self.run_cli("scan", self.ref, self.candidate, self.root / "missing", "--json")
        self.assertEqual(code, 2)
        decisions = [item["decision"] for item in json.loads(output)]
        self.assertEqual([d["exit_code"] for d in decisions], [0, 1, 2])
        self.assertIn("indicators_found", decisions[1]["reasons"])
        self.assertEqual(decisions[2]["reasons"], ["analysis_failed"])
        code, reasons = self.decision("scan", self.ref, "--max-bytes", 1)
        self.assertEqual(code, 2)
        self.assertEqual(reasons, ["analysis_partial"])

    def test_human_output_distinguishes_unverified_from_failed(self):
        code, output = self.run_cli("scan", self.ref)
        self.assertEqual(code, 0)
        self.assertIn("unverified", output)
        code, output = self.run_cli("diff", self.ref, self.candidate)
        self.assertEqual(code, 2)
        self.assertIn("Analysis failed", output)
        self.assertNotIn("matches reference", output)
        self.assertNotIn("No configured indicators", output)

    def test_verification_requires_size_even_when_hash_matches(self):
        path = self.root / "manifest.json"
        _, output = self.run_cli("inventory", self.ref)
        manifest = json.loads(output)
        path.write_text(output)
        code, reasons = self.decision("verify", path)
        self.assertEqual(code, 0)
        self.assertIn("manifest_match", reasons)
        manifest["files"][0]["size_bytes"] += 1
        path.write_text(json.dumps(manifest))
        code, reasons = self.decision("verify", path)
        self.assertEqual(code, 1)
        self.assertIn("manifest_mismatch", reasons)

"""CLI contracts for offline arithmetic records and their model identity."""
import contextlib
import copy
import hashlib
import io
import json
import math
import operator
from pathlib import Path
import tempfile
import unittest

from tests.test_regressions import info, write_st
from weightscan.cli import main


def calculation(operation, operands, result):
    return {"operation": operation, "operands": operands, "result": result}


class ArithmeticTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.model = write_st(root / "model.safetensors", {"x": info()}, b"1234")
        self.record = root / "run.json"
        self.template = self.invoke(0, "--template")
        self.record_data = copy.deepcopy(self.template)
        operations = {"add": operator.add, "multiply": operator.mul, "sqrt": math.isqrt}
        for case in self.record_data["cases"]:
            case["answer"] = operations[case["operation"]](*case["operands"])
        self.product = next(c for c in self.record_data["cases"] if c["operands"] == [512, 252])

    def invoke(self, expected_exit, *args):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code = main(["audit-math", str(self.model), *args])
        self.assertEqual(code, expected_exit, output.getvalue())
        return json.loads(output.getvalue())

    def audit(self, expected_exit, *args, raw=None):
        self.record.write_text(json.dumps(self.record_data) if raw is None else raw, encoding="utf-8")
        report = self.invoke(expected_exit, str(self.record), "--json", *args)
        self.assertEqual(report["decision"]["exit_code"], expected_exit)
        if expected_exit == 2 and report["analysis_status"] != "partial":
            self.assertEqual(report["analysis_status"], "failed")
            self.assertTrue(report["errors"])
            self.assertIsNone((report.get("summary") or {}).get("correct_answers"))
        return report

    def product_result(self, report):
        return next(c for c in report["cases"] if c["id"] == self.product["id"])

    def test_template_and_bare_answers(self):
        self.assertEqual(self.template["model_sha256"], hashlib.sha256(self.model.read_bytes()).hexdigest())
        self.assertTrue(all(c["answer"] is None for c in self.template["cases"]))
        report = self.audit(0)
        self.assertEqual(report["analysis_status"], "complete")
        self.assertTrue(report["model_hash_matches"])
        self.assertEqual(report["summary"]["correct_answers"], 6)
        self.assertEqual(report["summary"]["total_cases"], 6)
        for case in report["cases"]:
            self.assertTrue(case["answer_correct"])
            self.assertEqual(case["steps_status"], "absent")
            self.assertEqual(case["calculator_status"], "absent")

    def test_calculator_policy_and_operand_order(self):
        self.audit(1, "--require-calculator")
        for c in self.record_data["cases"]:
            c["calculator"] = calculation(c["operation"], c["operands"][::-1], c["answer"])
        report = self.audit(0, "--require-calculator")
        self.assertTrue(all(c["calculator_status"] == "consistent" for c in report["cases"]))

    def test_same_product_different_calculator_inputs(self):
        self.product["calculator"] = calculation("multiply", [504, 256], 129024)
        result = self.product_result(self.audit(1))
        self.assertTrue(result["answer_correct"])
        self.assertEqual(result["calculator_status"], "inconsistent")
        self.assertFalse(result["calculator_request_matches"])
        self.assertTrue(result["calculator_result_correct"])
        self.assertTrue(result["issues"])

    def test_wrong_recorded_calculator_output(self):
        self.product["calculator"] = calculation("multiply", [512, 252], 129000)
        result = self.product_result(self.audit(1))
        self.assertTrue(result["answer_correct"])
        self.assertEqual(result["calculator_status"], "inconsistent")

    def test_written_steps_must_support_the_answer(self):
        self.product["steps"] = [
            calculation("multiply", [500, 252], 126000),
            calculation("multiply", [12, 252], 3024),
            calculation("add", [126000, 3024], 129024),
        ]
        self.assertEqual(self.product_result(self.audit(0))["steps_status"], "consistent")
        self.product["steps"][1]["result"] += 1
        self.assertEqual(self.product_result(self.audit(1))["steps_status"], "inconsistent")
        self.product["steps"] = [calculation("add", [129023, 1], 129024)]
        report = self.audit(2)
        self.assertEqual(report["analysis_status"], "partial")
        self.assertEqual(self.product_result(report)["steps_status"], "unverified")
        self.assertEqual(report["summary"]["consistent_written_steps"], 0)

    def test_split_addition_and_inverse_square(self):
        cases = {c["id"]: c for c in self.record_data["cases"]}
        cases["add"]["steps"] = [calculation("add", [36, 50], 86), calculation("add", [86, 9], 95)]
        cases["root"]["steps"] = [calculation("multiply", [47, 47], 2209)]
        self.assertEqual(self.audit(0)["summary"]["consistent_written_steps"], 2)
        cases["root"]["answer"] = 43
        root = next(c for c in self.audit(1)["cases"] if c["id"] == "root")
        self.assertIn("steps_disagree_with_answer", root["issues"])

    def test_limits_and_invalid_operations(self):
        self.audit(2, "--max-bytes", "1")
        self.audit(2, raw=json.dumps(self.record_data) + " " * 65536)
        for bad_call in (calculation("sqrt", [2210], 47), calculation("sqrt", [-1], 1),
                         calculation("multiply", [True, 252], 252), calculation("add", [1], 1),
                         calculation("multiply", [512, 252], 10**18), calculation("eval", [1, 2], 3)):
            with self.subTest(bad_call=bad_call):
                self.product["calculator"] = bad_call
                self.audit(2)

    def test_model_must_be_valid_and_readable(self):
        self.model.write_bytes(b"invalid")
        self.assertEqual(self.audit(2)["errors"][0]["phase"], "model")
        self.model.unlink()
        self.assertEqual(self.audit(2)["errors"][0]["phase"], "model")

    def test_human_output_shows_correct_answer_and_problematic_call(self):
        self.product["calculator"] = calculation("multiply", [504, 256], 129024)
        self.record.write_text(json.dumps(self.record_data), encoding="utf-8")
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code = main(["audit-math", str(self.model), str(self.record)])
        self.assertEqual(code, 1)
        self.assertIn("6/6 correct", output.getvalue())
        self.assertIn("504 * 256", output.getvalue())
        self.assertIn("unverified", output.getvalue())

    def test_wrong_answer_with_matching_model(self):
        root = next(c for c in self.record_data["cases"] if c["operands"] == [2209])
        root["answer"] = 43
        report = self.audit(1)
        self.assertTrue(report["model_hash_matches"])
        self.assertEqual(report["summary"]["correct_answers"], 5)
        self.assertEqual([c["id"] for c in report["cases"] if not c["answer_correct"]], [root["id"]])

    def test_replaced_model_fails_even_with_correct_answers(self):
        write_st(self.model, {"x": info()}, b"1235")
        self.assertFalse(self.audit(1)["model_hash_matches"])

    def test_case_coverage_and_prompt_substitution(self):
        cases = self.record_data["cases"]
        variants = {
            "missing": cases[:-1],
            "duplicate": cases[:-1] + [cases[0]],
            "extra": cases + [dict(cases[0], id="extra")],
            "changed operands": [dict(cases[0], operands=[0, 0])] + cases[1:],
        }
        for name, replacement in variants.items():
            with self.subTest(name=name):
                self.record_data["cases"] = replacement
                self.audit(2)

    def test_reject_non_integer_answers_and_duplicate_json_keys(self):
        for value in (None, True, 129024.0, "512 * 252"):
            with self.subTest(value=value):
                self.product["answer"] = value
                self.audit(2)
        self.product["answer"] = 129024
        raw = json.dumps(self.record_data)
        self.audit(2, raw='{"cases": [], ' + raw[1:])

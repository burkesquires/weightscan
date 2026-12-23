"""Isolation, provenance and paired scoring of one-tensor restorations."""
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
from weightscan.arithmetic import (CONTROL_SUITE, HOLDOUT_SUITE, INTERACTION_SUITE,
                                   REPLICATION_SUITE, SUITE, SUITES, template)
from weightscan.cli import main


class SensitivityTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.protocol = dict(runtime="test", prompt_template="{question}", decoding="greedy", tools="disabled")
        self.source = self.model("source", 1, 2)
        self.baseline = self.model("base", 3, 4)
        self.x = self.model("x", 1, 4)
        self.y = self.model("y", 3, 2)
        self.record(self.source, {"add-3": 0, "add-4": 0})
        self.record(self.baseline, {"add": 0, "add-3": 0, "add-4": 0, "easy-11": 0})
        self.record(self.x, {"add-2": 0, "add-4": 1}, reverse=True)
        self.record(self.y, {"add": 0})

    def model(self, name, x, y, metadata=None):
        header = {"x": info(), "y": info(offsets=[4, 8])}
        if metadata:
            header["__metadata__"] = metadata
        return write_st(self.root / name, header, struct.pack("<ff", x, y))

    def record(self, model, overrides=None, reverse=False, controls=True):
        digest = hashlib.sha256(model.read_bytes()).hexdigest()
        run = template(digest, self.protocol, suite=CONTROL_SUITE if controls else SUITE)
        for case in run["cases"]:
            args = case["operands"]
            expected = {"add": sum, "multiply": math.prod,
                        "sqrt": lambda x: math.isqrt(x[0])}[case["operation"]](args)
            case["answer"] = (overrides or {}).get(case["id"], expected)
        if reverse:
            run["cases"].reverse()
        model.with_suffix(".json").write_text(json.dumps(run))

    def invoke(self, *variants, extra=(), fail=False, human=False):
        cmd = ["map-sensitivity", self.source, self.baseline, "--source-run", self.source.with_suffix(".json"),
               "--baseline-run", self.baseline.with_suffix(".json"), *extra]
        for v in variants:
            cmd.extend(["--variant", v, v.with_suffix(".json")])
        if not human:
            cmd.append("--json")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            result = main(list(map(str, cmd)))
        self.assertEqual(result, 2 if fail else 0, out.getvalue()[:400])
        if human:
            return out.getvalue()
        report = json.loads(out.getvalue())
        self.assertFalse(report["execution_verified"])
        self.assertEqual(result, report["decision"]["exit_code"])
        if fail:
            self.assertNotIn("variants", report)
            self.assertTrue(report["errors"])
        return report

    def test_map_joins_by_id_and_distinguishes_four_types_of_change(self):
        result = self.invoke(self.y, self.x, extra=("--chunk-bytes", 1))
        self.assertEqual((result["tested_tensors"], result["changed_tensors"]), (2, 2))
        self.assertIsNone(result["baseline_repeat"])
        x = result["variants"]["x"]
        scores = x["scores"]["all"]
        self.assertEqual(scores["recovered"], ["add", "easy-11"])
        self.assertEqual(scores["source_losses"], 2)
        self.assertEqual(scores["other_gains"], ["add-3"])
        self.assertEqual(scores["lost"], ["add-2"])
        self.assertEqual(scores["wrong_to_wrong"], ["add-4"])
        self.assertEqual((scores["changed_answers"], scores["net_correct"]), (5, 2))
        self.assertEqual(x["scores"]["original"]["total"], 60)
        self.assertEqual(x["scores"]["easy"]["net_correct"], 1)
        self.assertEqual(x["scores"]["multiply"]["recovered"], ["easy-11"])
        self.assertEqual(x["scores"]["sqrt"]["source_losses"], 0)
        self.assertEqual(x["answers"][0], result["cases"][0]["expected"])
        self.assertEqual(x["source_to_baseline"]["rmse"], 2)
        self.assertIn("Recovered", self.invoke(self.x, human=True))

    def test_rejects_confounds_and_never_returns_partial_ranking(self):
        for bad in (self.baseline, self.source, self.x, self.model("mutated", 3, 7),
                    self.model("meta", 3, 2, {"tokenizer": "other"}),
                    write_st(self.root / "missing", {"x": info()}, b"\0" * 4),
                    write_st(self.root / "shape", {"x": info(shape=[]), "y": info(offsets=[4, 8])},
                             struct.pack("<ff", 3, 2))):
            with self.subTest(model=bad):
                self.record(bad)
                self.invoke(self.x, bad, fail=True)

    def test_protocol_hash_and_direct_answer_policy(self):
        path = self.x.with_suffix(".json")
        original = path.read_text()
        for kind in ("sha", "runtime", "tools", "calculator", "steps", "missing", "operands", "legacy"):
            with self.subTest(kind=kind):
                run = json.loads(original)
                c = run["cases"][0]
                if kind == "sha":
                    run["model_sha256"] = "0" * 64
                elif kind in ("runtime", "tools"):
                    run["protocol"][kind] = "other"
                elif kind in ("calculator", "steps"):
                    event = dict(operation="add", operands=[1, 2], result=3)
                    c[kind] = [event] if kind == "steps" else event
                elif kind == "missing":
                    run["cases"].pop()
                elif kind == "operands":
                    c["operands"] = [4]
                else:
                    run = template(run["model_sha256"])
                    for case in run["cases"]:
                        case["answer"] = 0
                path.write_text(json.dumps(run))
                self.invoke(self.x, fail=True)

    def test_repeats_check_answers_including_wrong_to_wrong(self):
        path = self.root / "repeat.json"
        run = json.loads(self.baseline.with_suffix(".json").read_text())
        run["cases"].reverse()
        path.write_text(json.dumps(run))
        args = ("--repeat-run", path)
        self.assertTrue(self.invoke(self.x, extra=args)["baseline_repeat"]["answers_match"])
        run["cases"][-1]["answer"] = 1
        path.write_text(json.dumps(run))
        self.invoke(self.x, extra=args, fail=True)
        self.invoke(self.x, extra=("--repeat-run", self.x.with_suffix(".json")), fail=True)

    def test_budgets_and_file_changes(self):
        for args in (("--max-bytes", 10), ("--max-header-bytes", 8), ("--max-seconds", "1e-20")):
            result = self.invoke(self.x, extra=args, fail=True)
            self.assertEqual(result["errors"][0]["code"], "resource_limit")
        with patch("weightscan.sensitivity.stat_identity", side_effect=[(1, 2, 3)]*9 + [(1, 2, 4)]):
            self.assertIn("changed", self.invoke(self.x, fail=True)["errors"][0]["message"])

    def test_gguf_packed_q4_exact_restoration_and_typed_metadata(self):
        def make(path, f16, other, kind=4):
            data = struct.pack("<32e", *([1.0]*32)) if f16 else struct.pack("<e", 1) + bytes([0x88]*16)
            write_gguf(path, [("x", (32,), 1 if f16 else 2, 0, data),
                              ("y", (1,), 0, 64 if f16 else 32, struct.pack("<f", other))],
                       metadata=[("count", kind, struct.pack("<I", 1))])
            self.record(path, controls=False)

        make(self.source, True, 1)
        make(self.baseline, False, 2)
        make(self.x, True, 2)
        row = self.invoke(self.x)["variants"]["x"]
        self.assertEqual(row["tensor_bytes_added"], 46)
        self.assertEqual(row["baseline_tensor"]["dtype"], "Q4_0")
        self.assertEqual(row["source_to_baseline"]["rmse"], 1.0)
        self.assertNotIn("easy", row["scores"])
        make(self.x, True, 2, kind=5)
        self.invoke(self.x, fail=True)

    def test_controls_template_and_mixed_suites(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(main(["audit-math", str(self.x), "--template", "--controls"]), 0)
        run = json.loads(out.getvalue())
        self.assertEqual((run["suite"], len(run["cases"])), ("arithmetic-90-v1", 90))
        self.assertEqual(run["cases"][60]["operands"], [1, 2])
        self.record(self.x, controls=False)
        self.invoke(self.x, fail=True)

    def test_holdout_is_disjoint_even_when_operands_are_reversed(self):
        def keys(suite):
            return {(op, tuple(sorted(pair))) for _, op, pair in SUITES[suite]}

        self.assertEqual(len(keys(HOLDOUT_SUITE)), 60)
        self.assertFalse(keys(HOLDOUT_SUITE) & keys(CONTROL_SUITE))
        for model in (self.source, self.baseline, self.x):
            run = template(hashlib.sha256(model.read_bytes()).hexdigest(),
                           self.protocol, suite=HOLDOUT_SUITE)
            for case in run["cases"]:
                case["answer"] = 0
                if case["id"].startswith("holdout-carry-"):
                    a, b = map(str, case["operands"])
                    self.assertTrue(any(int(x) + int(y) >= 10 for x, y in zip(a, b)))
            model.with_suffix(".json").write_text(json.dumps(run))
        scores = self.invoke(self.x)["variants"]["x"]["scores"]
        self.assertEqual(scores["holdout_carry"]["total"], 20)
        self.assertEqual(scores["holdout_add"]["total"], 20)
        self.assertEqual(scores["multiply"]["total"], 20)
        self.assertNotIn("sqrt", scores)
        self.assertEqual(scores["all"]["source_losses"], 0)

    def test_matched_replication_template(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(main(["audit-math", str(self.x), "--template", "--replication"]), 0)
        run = json.loads(out.getvalue())
        self.assertEqual(run["suite"], REPLICATION_SUITE)
        questions = [(c["id"], c["operation"], c["operands"]) for c in run["cases"]]
        self.assertEqual(hashlib.sha256(json.dumps(questions).encode()).hexdigest(),
                         "9e04e719cfd2cbd732207b10561b2b4029fe4e6fedc50c2b02ee21229ef4e55b")
        previous = {(op, tuple(sorted(args))) for suite, cases in SUITES.items() if suite != REPLICATION_SUITE
                    for _, op, args in cases}
        self.assertEqual(len({(op, tuple(sorted(args))) for _, op, args in questions} - previous), 120)
        for key, op, (a, b) in questions:
            group = key.split("-")[1]
            if group == "product":
                self.assertTrue(op == "multiply" and 11 <= a <= 49 and 2 <= b <= 9)
            else:
                digits = 4 if group == "long" else 2
                self.assertEqual((op, len(str(a)), len(str(b))), ("add", digits, digits))
                self.assertEqual(any(int(x) + int(y) >= 10 for x, y in zip(str(a), str(b))), group != "plain")
        for path in (self.source, self.baseline, self.x):
            run = template(hashlib.sha256(path.read_bytes()).hexdigest(), self.protocol, suite=REPLICATION_SUITE)
            for case in run["cases"]:
                case["answer"] = 0
            path.with_suffix(".json").write_text(json.dumps(run))
        scores = self.invoke(self.x)["variants"]["x"]["scores"]
        for label in ("replication_plain", "replication_carry", "replication_long", "multiply"):
            self.assertEqual(scores[label]["total"], 30)
        self.record(self.x)
        self.invoke(self.x, fail=True)

    def test_interaction_dispatch_and_fixed_strata(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(main(["audit-math", str(self.x), "--template", "--interaction"]), 0)
        run = json.loads(out.getvalue())
        self.assertEqual(run["suite"], INTERACTION_SUITE)
        self.assertEqual(len(run["cases"]), 120)
        seen = {(op, tuple(sorted(args))) for suite, cases in SUITES.items() if suite != INTERACTION_SUITE
                for _, op, args in cases}
        groups = {}
        for c in run["cases"]:
            group = c["id"].split("-")[1]
            groups[group] = groups.get(group, 0) + 1
            a, b = c["operands"]
            key = (c["operation"], tuple(sorted([a, b])))
            self.assertNotIn(key, seen)
            seen.add(key)
            if group == "product":
                self.assertEqual((c["operation"], len(str(a)), len(str(b))), ("multiply", 2, 1))
            else:
                n = 4 if group == "long" else 2
                self.assertEqual((c["operation"], len(str(a)), len(str(b))), ("add", n, n))
                carried = any(int(x) + int(y) >= 10 for x, y in zip(str(a), str(b)))
                self.assertEqual(carried, group != "plain")
        self.assertEqual(groups, {"plain": 30, "carry": 30, "long": 30, "product": 30})

    def test_pair_tracks_overlap_new_gains_and_interference_by_id(self):
        # Add a third tensor so the joint trial differs from the original source.
        for model, data, misses in (
                (self.source, (1, 2, 5), []), (self.baseline, (3, 4, 6), [1, 2, 3, 4]),
                (self.x, (1, 4, 6), [3, 4, 5, 6]), (self.y, (3, 2, 6), [2, 4, 5]),
                (self.root / "joint", (1, 2, 6), [3, 6, 7])):
            write_st(model, {"x": info(), "y": info(offsets=[4, 8]), "z": info(offsets=[8, 12])},
                     struct.pack("<fff", *data))
            self.record(model, {("add" if i == 1 else f"add-{i}"): 0 for i in misses},
                        reverse=model.name == "joint")
        args = ("--pair", self.root / "joint", self.root / "joint.json")
        report = self.invoke(self.x, self.y, extra=args)
        self.assertEqual(report["schema_version"], "weightscan-interaction-1")
        joint = report["pair"]
        self.assertEqual(joint["tensors"], ["x", "y"])
        self.assertIsNone(joint["repeat"])
        self.assertEqual(joint["scores"]["all"]["net_correct"], 1)
        effects = joint["interactions"]["all"]
        self.assertEqual(effects["interaction_correct"], 0)
        self.assertEqual(effects["vs_best_single"], 0)
        self.assertEqual(effects["shared_single_gains"], ["add"])
        self.assertEqual(effects["retained_single_gains"], ["add", "add-2"])
        self.assertEqual(effects["lost_single_gains"], ["add-3"])
        self.assertEqual(effects["pair_only_gains"], ["add-4"])
        self.assertEqual(effects["shared_single_losses"], ["add-5"])
        self.assertEqual(effects["avoided_single_losses"], ["add-5"])
        self.assertEqual(effects["pair_only_losses"], ["add-7"])
        self.assertEqual(joint["interactions"]["original"], effects)
        self.assertEqual(joint, self.invoke(self.y, self.x, extra=args)["pair"])
        self.assertIn("Both together", self.invoke(self.x, self.y, extra=args, human=True))
        self.invoke(self.x, self.y, extra=("--pair", self.source, self.source.with_suffix(".json")), fail=True)

    def test_pair_rejects_missing_duplicate_mismatched_or_modified_targets(self):
        def pair(model):
            return ("--pair", model, model.with_suffix(".json"))

        a = pair(self.source)
        self.invoke(self.x, extra=a, fail=True)
        self.invoke(self.x, self.y, self.x, extra=a, fail=True)
        self.invoke(self.x, self.x, extra=a, fail=True)
        self.invoke(self.x, self.y, extra=pair(self.x), fail=True)
        self.invoke(self.x, self.y, extra=("--pair", self.source, self.y.with_suffix(".json")), fail=True)
        for bad in (self.model("changed", 1, 9), self.model("metadata", 1, 2, {"key": "value"})):
            self.record(bad)
            self.invoke(self.x, self.y, extra=pair(bad), fail=True)
        # A third file with a different record of the same bytes can be unstable.
        repeat = self.root / "independent.json"
        source_run = self.source.with_suffix(".json")
        repeat.write_bytes(source_run.read_bytes())
        repeat_args = ("--pair-repeat-run", repeat)
        self.invoke(self.x, self.y, extra=repeat_args, fail=True)
        self.assertTrue(self.invoke(self.x, self.y, extra=a + repeat_args)["pair"]["repeat"]["answers_match"])
        run = json.loads(repeat.read_text())
        run["cases"][2]["answer"] += 1
        repeat.write_text(json.dumps(run))
        self.invoke(self.x, self.y, extra=a + repeat_args, fail=True)
        self.invoke(self.x, self.y, extra=a + ("--pair-repeat-run", self.x.with_suffix(".json")), fail=True)

    def test_interaction_sign_distinguishes_overlap_from_new_gains(self):
        self.record(self.source)
        self.record(self.baseline, {"add": 0})
        args = ("--pair", self.source, self.source.with_suffix(".json"))
        for misses, contrast, difference in (({}, -1, 0), ({"add": 0}, 1, 1)):
            for single in (self.x, self.y):
                self.record(single, misses)
            report = self.invoke(self.x, self.y, extra=args)
            effects = report["pair"]["interactions"]
            self.assertEqual(effects["all"]["interaction_correct"], contrast)
            self.assertEqual(effects["add"]["vs_best_single"], difference)
            self.assertEqual(effects["easy"]["interaction_correct"], 0)
        # Even a late budget failure must discard otherwise valid single results.
        self.invoke(self.x, self.y, extra=args + ("--max-bytes", report["processing_bytes_read"] - 1), fail=True)

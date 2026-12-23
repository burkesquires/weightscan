"""Keep calibration, challenge questions and evidence checks independent."""
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest

from tests.test_regressions import info, write_st
from weightscan.arithmetic import SUITES, read_run
from weightscan.cli import main
from weightscan.difficulty import (BANDS, CALIBRATION, CALIBRATION_SUITE,
                                   CHALLENGE, CHALLENGE_SUITE, SELECTED)
from weightscan.sensitivity import _groups


ROOT = Path(__file__).resolve().parents[1]
HAS_STUDY = (ROOT / "tools" / "analyze_difficulty.py").is_file()
if HAS_STUDY:
    from tools import analyze_difficulty as study


class DifficultyTests(unittest.TestCase):
    def test_frozen_disjoint_operands_and_band_definitions(self):
        seen = {(op, tuple(sorted(args))) for suite, cases in SUITES.items()
                if suite not in (CALIBRATION_SUITE, CHALLENGE_SUITE) for _, op, args in cases}
        for rows, digest in [
                (CALIBRATION, "f4af9fca26a0a9b5481deb3a6506163e0453c9b4828febc2426fd36b2d49bf8a"),
                (CHALLENGE, "ea45eacfb3ffa3ab41faecfabfc4670eb4f48bd57a7cf22db4ade5a894db92e0")]:
            self.assertEqual(hashlib.sha256(json.dumps(rows).encode()).hexdigest(), digest)
            for label, op, (a, b) in rows:
                key = op, tuple(sorted((a, b)))
                self.assertNotIn(key, seen)
                seen.add(key)
                band = label.split("-")[1]
                self.assertEqual((op, len(str(a)), len(str(b))), BANDS[band])
                if op == "add":
                    self.assertTrue(any(int(x) + int(y) >= 10 for x, y in zip(str(a), str(b))))
                else:
                    self.assertGreaterEqual(b, 2)
                    if band == "m21":
                        self.assertGreaterEqual(a, 51)

    def test_templates_and_group_coverage(self):
        with TemporaryDirectory() as tmp:
            model = write_st(Path(tmp) / "model", {"x": info()}, bytes(4))
            path = Path(tmp) / "run.json"
            for flag, suite, prefix, bands, count in [
                    ("--difficulty", CALIBRATION_SUITE, "calibration", BANDS, 12),
                    ("--challenge", CHALLENGE_SUITE, "challenge", SELECTED, 30)]:
                out = io.StringIO()
                with redirect_stdout(out):
                    self.assertEqual(main(["audit-math", str(model), "--template", flag]), 0)
                run = json.loads(out.getvalue())
                self.assertEqual(run["suite"], suite)
                self.assertEqual(len(run["cases"]), 120)
                groups = _groups(suite)
                self.assertEqual([k for band in bands for k in groups[f"{prefix}_{band}"]], groups["all"])
                self.assertTrue(all(len(groups[f"{prefix}_{band}"]) == count for band in bands))
                for case in run["cases"]:
                    case["answer"] = 0
                run["protocol"] = dict(runtime="test", prompt_template="{question}",
                                       decoding="greedy", tools="disabled")
                path.write_text(json.dumps(run, indent=2))
                self.assertEqual(read_run(path)[0], run)
                run["cases"][0]["operands"][0] += 1
                path.write_text(json.dumps(run))
                with self.assertRaisesRegex(ValueError, "Question changed"):
                    read_run(path)


@unittest.skipUnless(HAS_STUDY, "The study scripts and evidence are in the source checkout")
class DifficultyEvidenceTests(unittest.TestCase):
    def test_selection_uses_both_baselines_with_stable_ties(self):
        scores = {name: dict.fromkeys(BANDS, 8) for name in ("pure", "mixed")}
        self.assertEqual(study.select_bands(scores), ("a5", "a6", "m21", "m31"))
        scores["pure"]["a5"] = 0
        scores["mixed"]["m21"] = 12
        self.assertEqual(study.select_bands(scores), ("a6", "a7", "m31", "m41"))
        result = study.calibration(study.STUDY / "calibration")
        self.assertEqual(tuple(result["selected"]), SELECTED)
        study.check_split()

    def test_calibration_rejects_substituted_model_or_tool_use(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "calibration"
            shutil.copytree(study.STUDY / "calibration", folder)
            file = folder / "pure.json"
            original = file.read_text()
            for defect in ("model", "steps", "runtime", "suite"):
                with self.subTest(defect=defect):
                    run = json.loads(original)
                    if defect == "steps":
                        run["cases"][0]["steps"] = [dict(operation="add", operands=[2, 3], result=5)]
                    elif defect == "model":
                        run["model_sha256"] = "a" * 64
                    elif defect == "runtime":
                        run["protocol"]["runtime"] = "other"
                    else:
                        run["suite"] = CHALLENGE_SUITE
                    file.write_text(json.dumps(run))
                    with self.assertRaises(ValueError):
                        study.calibration(folder)

    def test_complete_study_and_pair_against_gate_zero(self):
        result = study.summarize()
        self.assertEqual(result, study.load_report(study.STUDY / "summary.json"))
        for name in ("pure", "mixed"):
            condition = result[name]
            target = condition["pairs"]["0+11"]
            alone = condition["gates"]["0"]
            effect = condition["effects"]["vs_gate_0"]["answers"]
            self.assertEqual(effect, target["correct"] - alone["correct"])
            changes = condition["target_changes"]
            self.assertEqual(effect, sum((r["pair"] == r["expected"]) - (r["gate_0"] == r["expected"])
                                         for r in changes))
            for row in [*condition["pairs"].values(), *condition["gates"].values()]:
                self.assertEqual(sum(row["by_band"].values()), row["correct"])
                self.assertEqual(row["correct"] - condition["baseline"], row["fixed"] - row["lost"])
            self.assertEqual(len(condition["gates"]), 28 if name == "mixed" else 8)
        self.assertEqual(set(result["mixed"]["gates"]), {str(i) for i in range(28)})
        self.assertEqual(result["mixed_minus_pure"]["gain"]["answers"],
                         result["mixed"]["pairs"]["0+11"]["gain"] - result["pure"]["pairs"]["0+11"]["gain"])

    def test_missing_relabelled_or_unmatched_gate_prevents_map(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "mixed"
            shutil.copytree(study.STUDY / "mixed", folder)
            matched = study.load_cell(folder, "large-mixed", suite=CHALLENGE_SUITE)
            file = folder / "gate-1-report.json"
            original = file.read_text()
            for defect in ("missing", "relabelled", "reused", "shape", "hash"):
                with self.subTest(defect=defect):
                    data = json.loads(original)
                    key = "blk.1.ffn_gate.weight"
                    if defect == "missing":
                        file.unlink()
                    else:
                        if defect == "relabelled":
                            data["variants"]["blk.9.ffn_gate.weight"] = data["variants"].pop(key)
                        elif defect == "reused":
                            data["variants"][key] = matched[0]["variants"]["blk.0.ffn_gate.weight"]
                        elif defect == "shape":
                            data["variants"][key]["baseline_tensor"]["shape"] = [1, 1]
                        else:
                            del data["variants"][key]["baseline_tensor_sha256"]
                        file.write_text(json.dumps(data))
                    with self.assertRaises(ValueError):
                        study.all_singles(folder, matched, full_map=True)

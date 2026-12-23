"""Source-only tests for the published study checker and optional record export."""
from contextlib import redirect_stdout
from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "docs" / "pilot"
HAS_CHECKER = (ROOT / "tools" / "check_sensitivity_pilot.py").is_file()
if HAS_CHECKER:
    from tools.check_sensitivity_pilot import check, check_published, check_replication, load_report


@unittest.skipUnless(HAS_CHECKER, "The study checker and reports live in the source checkout")
class PilotEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.pair = load_report(PILOT / "interaction" / "interaction.json")

    def test_published_studies_round_trip_and_check_repeats(self):
        output = self.directory / "replay"
        with redirect_stdout(io.StringIO()):
            check_published(PILOT, output)
            check_replication(PILOT / "replication", output / "replication")
        pair = output / "pairs" / "interaction"
        for key, name in (("source", "fp16"), ("baseline", "q4"), ("pair", "pair")):
            raw = (pair / f"{name}.json").read_bytes()
            self.assertEqual(hashlib.sha256(raw).hexdigest(), self.pair[key]["record_sha256"])
        self.assertEqual((pair / "q4.json").read_bytes(), (pair / "repeat.json").read_bytes())
        self.assertEqual((pair / "pair.json").read_bytes(), (pair / "pair-repeat.json").read_bytes())
        self.assertEqual(len(list((output / "map").glob("*.json"))), 47)
        self.assertEqual(len(list((output / "replication").glob("*/pair.json"))), 4)

    def test_missing_scores_events_or_question_evidence_prevent_export(self):
        report = self.pair
        key = next(iter(report["variants"]))
        missing = [
            ("pair",), ("pair", "scores", "add"), ("pair", "interactions", "multiply"),
            ("pair", "scores", "all", "lost"), ("pair", "interactions", "all", "pair_only_gains"),
            ("pair", "repeat"), ("baseline_repeat",), ("variants", key, "scores", "all"),
            ("variants", key, "answers"), ("cases", 0, "expected"),
        ]
        for path in missing:
            with self.subTest(path=path):
                damaged = deepcopy(report)
                parent = damaged
                for part in path[:-1]:
                    parent = parent[part]
                del parent[path[-1]]
                destination = self.directory / "replay"
                with self.assertRaises(ValueError):
                    check(damaged, destination)
                self.assertFalse(destination.exists())

    def test_corrupted_values_are_not_reported_as_matches(self):
        changes = [
            (("schema_version",), "weightscan-sensitivity-1"),
            (("execution_verified",), True), (("errors",), ["failed"]),
            (("pair", "scores", "all", "lost"), []),
            (("pair", "scores", "all", "variant_correct"), 44.0),
            (("pair", "interactions", "all", "interaction_correct"), 0),
            (("pair", "interactions", "all", "lost_single_gains"), []),
            (("pair", "answers", 0), 0), (("pair", "tensor_bytes_added"), 1),
            (("pair", "repeat", "answers_match"), False),
            (("baseline_repeat", "answers_match"), False), (("baseline_repeat", "record_sha256"), "a"*64),
            (("cases", 0, "expected"), 0), (("protocol", "tools"), "available"),
            (("source", "model_sha256"), "a"*64),
        ]
        for path, bad in changes:
            with self.subTest(path=path):
                damaged = deepcopy(self.pair)
                parent = damaged
                for part in path[:-1]:
                    parent = parent[part]
                parent[path[-1]] = bad
                with self.assertRaises(ValueError):
                    check(damaged, None)

    def test_subset_cannot_replace_the_full_published_sweep(self):
        folder = self.directory / "sensitivity"
        folder.mkdir()
        path = folder / "map.json"
        report = load_report(PILOT / "sensitivity" / "map.json")
        report["variants"].popitem()
        report["tested_tensors"] -= 1
        path.write_text(json.dumps(report))
        with self.assertRaisesRegex(ValueError, "Unexpected suite"):
            check_published(self.directory)
        report["variants"] = {}
        report["tested_tensors"] = 0
        with self.assertRaises(ValueError):
            check(report, None)

    def test_duplicate_keys_rejected(self):
        bad = self.directory / "duplicate.json"
        bad.write_text('{"scores": {}, "scores": {}}')
        with self.assertRaisesRegex(ValueError, "duplicate JSON key"):
            load_report(bad)

    def test_joint_run_must_reproduce_prior_inputs_before_export(self):
        for folder in ("sensitivity", "interaction"):
            target = self.directory / folder
            target.mkdir()
            for original in (PILOT / folder).glob("*.json"):
                report = load_report(original)
                if original.name == "controls.json":
                    report["source"]["size_bytes"] += 1
                (target / original.name).write_text(json.dumps(report))
        export = self.directory / "export"
        with self.assertRaisesRegex(ValueError, "Replayed inputs"):
            check_published(self.directory, export)
        self.assertFalse(export.exists())

    def test_control_mismatch_blocks_export_of_entire_comparison(self):
        folder = PILOT / "replication"
        for source in folder.glob("*-report.json"):
            report = load_report(source)
            if "12-23" in source.name:
                report["pair"]["size_bytes"] += 1
            (self.directory / source.name).write_text(json.dumps(report))
        output = self.directory / "replay"
        with redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "Unmatched"):
            check_replication(self.directory, output)
        self.assertFalse(output.exists())

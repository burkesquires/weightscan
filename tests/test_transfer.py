"""Evidence and paired resampling checks for the optional source-tree study."""
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
HAS_TOOLS = (ROOT / "tools" / "analyze_transfer.py").is_file()
if HAS_TOOLS:
    from tools import analyze_transfer as study


@unittest.skipUnless(HAS_TOOLS, "Transfer study lives in the checkout")
class TransferTests(unittest.TestCase):
    def test_pairing_and_strata(self):
        samples = study.sample_indices()
        self.assertEqual(samples.shape, (20000, 120))
        for index in range(4):
            group = samples[:, index * 30:(index + 1) * 30]
            self.assertEqual((group.min(), group.max()), (index * 30, index * 30 + 29))
        # Every resample of a constant per-group effect has the same total.
        values = np.repeat([1, 0, 1, -1], 30)
        self.assertEqual(study.estimate(values, samples, 3), {"answers": 10, "range_95": [10, 10]})

    def test_control_contrast_is_a_paired_average(self):
        reports = study.load_cell(study.PILOT / "replication", "small-pure")
        effects = study.contrasts(reports)
        self.assertEqual(effects["gain"][0].sum(), 7)
        self.assertEqual(effects["interaction"][0].sum(), 1)
        values, divisor = effects["vs_mean_control"]
        self.assertEqual((values.sum(), divisor), (3*41 - 38 - 35 - 30, 3))
        effects = study.contrasts([reports[0]] * 4)
        self.assertTrue(np.all(effects["vs_mean_control"][0] == 0))

    def test_storage_mismatch_and_wrong_checkpoint_rejected(self):
        src = study.PILOT / "replication"
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            for report in src.glob("pair-*-report.json"):
                (folder / report.name).write_bytes(report.read_bytes())
            file = folder / "pair-2-13-report.json"
            original = file.read_text()
            for field in ("type", "cost", "source"):
                with self.subTest(field=field):
                    data = json.loads(original)
                    if field == "type":
                        next(iter(data["variants"].values()))["baseline_tensor"]["dtype"] = "GGML_TYPE_6"
                    elif field == "cost":
                        data["pair"]["size_bytes"] += 1
                    else:
                        data["source"]["model_sha256"] = "0" * 64
                    file.write_text(json.dumps(data))
                    with self.assertRaises(ValueError):
                        study.load_cell(folder, "small-pure")

    def test_conversion_must_match_the_build_including_non_gate_types(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "large-mixed"
            shutil.copytree(study.PILOT / "transfer" / "large-mixed", folder)
            path = folder / "conversion.json"
            original = path.read_text()
            for field in ("storage_counts", "recipe", "quantizer_sha256", "baseline_sha256"):
                with self.subTest(field=field):
                    data = json.loads(original)
                    if field == "storage_counts":
                        data[field]["GGML_TYPE_14"] -= 1
                        data[field]["F32"] += 1
                    else:
                        data[field] = "0" * 64
                    path.write_text(json.dumps(data))
                    with self.assertRaisesRegex(ValueError, "conversion details"):
                        study.load_cell(folder, "large-mixed")

    def test_relabeling_target_as_control_does_not_count_as_another_trial(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            path = folder / "pair-0-11-report.json"
            shutil.copyfile(study.PILOT / "replication" / path.name, path)
            target = json.loads(path.read_text())
            names = ["blk.2.ffn_gate.weight", "blk.13.ffn_gate.weight"]
            target["variants"] = dict(zip(names, target["variants"].values()))
            target["pair"]["tensors"] = sorted(names)
            (folder / "pair-2-13-report.json").write_text(json.dumps(target))
            with self.assertRaisesRegex(ValueError, "Reused intervention"):
                study.load_cell(folder, "small-pure")

    def test_publication_contains_complete_crossed_design(self):
        summary = study.summarize()
        self.assertEqual(len(summary["conditions"]), 4)
        self.assertEqual(len(summary["paired_differences"]), 4)
        self.assertEqual(len(summary["reference_fixes"]), 8)
        self.assertEqual({k: v["reference_fixes_already_correct"] for k, v in summary["conditions"].items()},
                         {"small-pure": 0, "small-mixed": 8, "large-pure": 7, "large-mixed": 8})
        for result in summary["conditions"].values():
            target, *controls = result["pairs"]
            self.assertEqual(target["blocks"], [0, 11])
            self.assertEqual(len(controls), 3)
            for pair in result["pairs"]:
                self.assertEqual(pair["correct"] - result["baseline"], pair["fixed"] - pair["lost"])
                self.assertEqual(pair["interaction"],
                                 pair["correct"] + result["baseline"] - sum(pair["singles"]))
            self.assertEqual(result["target"]["vs_mean_control"]["answers"],
                             round(target["correct"] - sum(c["correct"] for c in controls) / 3, 2))

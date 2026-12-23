"""Offline manifest and sharded index contracts."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from weightscan.cli import main
from weightscan.inventory import discover, resolve_shards
from tests.test_regressions import info, write_st


class InventoryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.a = write_st(self.root / "part1.safetensors", {"a": info()}, b"1234")
        self.b = write_st(self.root / "part2.safetensors", {"b": info()}, b"5678")
        self.index = self.root / "model.safetensors.index.json"
        self.index.write_text(json.dumps({"metadata": {"total_size": 8},
            "weight_map": {"a": self.a.name, "b": self.b.name}}))

    def cli(self, *args):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code = main(list(map(str, args)))
        return code, json.loads(output.getvalue())

    def test_inventory_and_verify_round_trip(self):
        code, manifest = self.cli("inventory", self.root)
        self.assertEqual(code, 0)
        self.assertEqual(len(manifest["files"]), 3)
        self.assertEqual(manifest["analysis_status"], "complete")
        self.assertTrue(manifest["files"][0]["tensors"][0]["sha256"])
        saved = self.root / "approved.json"
        saved.write_text(json.dumps(manifest))
        code, results = self.cli("verify", saved, "--json")
        self.assertEqual(code, 0)
        self.assertTrue(all(r["manifest_integrity"] == "identical" for r in results))
        self.b.write_bytes(self.b.read_bytes()[:-1] + b"9")
        code, results = self.cli("verify", saved, "--json")
        self.assertEqual(code, 1)
        self.assertEqual(sum(r["manifest_integrity"] == "different" for r in results), 1)

    def test_index_inventory_requires_all_shards(self):
        self.assertEqual(len(discover(self.index)[1]), 2)
        self.b.unlink()
        code, result = self.cli("inventory", self.index)
        self.assertEqual(code, 2)
        self.assertEqual(result["analysis_status"], "failed")

    def test_index_names_sizes_and_duplicate_keys(self):
        cases = [{"weight_map": {"renamed": self.a.name}},
                 {"weight_map": {"a": self.a.name}, "metadata": {"total_size": 100}},
                 {"weight_map": []}, {"weight_map": {}},
                 {"weight_map": {"a": self.a.name}, "metadata": []}]
        for value in cases:
            with self.subTest(value=value):
                self.index.write_text(json.dumps(value))
                with self.assertRaises(ValueError):
                    resolve_shards(self.index)
        self.index.write_text('{"weight_map":{"a":"part1.safetensors","a":"part2.safetensors"}}')
        with self.assertRaises(ValueError):
            resolve_shards(self.index)

    def test_index_unsafe_paths(self):
        for name in ("../outside", str(self.a), "C:/outside", "..\\outside", "", None, "missing.safetensors"):
            with self.subTest(name=name):
                self.index.write_text(json.dumps({"weight_map": {"a": name}}))
                self.assertEqual(self.cli("inventory", self.index)[0], 2)

    def test_symlink_escape_rejected(self):
        with tempfile.TemporaryDirectory() as outside:
            target = write_st(Path(outside) / "outside.safetensors", {"a": info()}, b"1234")
            (self.root / "escape.safetensors").symlink_to(target)
            self.assertEqual(self.cli("inventory", self.root)[0], 2)

    def test_manifest_missing_duplicate_unsafe_and_bad_digest(self):
        _, manifest = self.cli("inventory", self.a)
        saved = self.root / "manifest.json"
        for change in (lambda m: m["files"][0].update(path="../outside"),
                       lambda m: m["files"][0].update(sha256="bad"),
                       lambda m: m["files"].append(m["files"][0]),
                       lambda m: m.update(analysis_status="partial"),
                       lambda m: m.update(files=[]),
                       lambda m: m["files"][0].update(path="missing.safetensors")):
            value = json.loads(json.dumps(manifest))
            change(value)
            saved.write_text(json.dumps(value))
            self.assertEqual(self.cli("verify", saved, "--json")[0], 2)

    def test_root_override_and_manifest_budget(self):
        _, manifest = self.cli("inventory", self.a)
        with tempfile.TemporaryDirectory() as other:
            saved = Path(other) / "manifest.json"
            saved.write_text(json.dumps(manifest))
            self.assertEqual(self.cli("verify", saved, "--root", self.root, "--json")[0], 0)
            self.assertEqual(self.cli("verify", saved, "--root", self.root, "--json", "--max-header-bytes", 10)[0], 2)
        self.assertEqual(self.cli("inventory", self.a, "--max-bytes", 1)[0], 2)

    def test_empty_inventory_is_error(self):
        with tempfile.TemporaryDirectory() as empty:
            self.assertEqual(self.cli("inventory", empty)[0], 2)


if __name__ == "__main__":
    unittest.main()

"""Harmless parser, integrity, coverage and CLI regression fixtures."""
import contextlib
import gzip
import io
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from weightscan.analysis import analyze_tensor, diff_tensor_bytes, scan_magic_bytes
from weightscan.cli import _scan_file, _to_jsonable, main
from weightscan.formats import TensorRef, parse_file, ResourceLimit, UnsupportedFormat


def write_st(path, header, data=b"", raw_header=None):
    raw = raw_header if raw_header is not None else json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + data)
    return path


def info(dtype="F32", shape=None, offsets=None):
    return {"dtype": dtype, "shape": [1] if shape is None else shape,
            "data_offsets": [0, 4] if offsets is None else offsets}


def string(value):
    raw = value.encode()
    return struct.pack("<Q", len(raw)) + raw


def write_gguf(path, tensors=None, metadata=(), version=3, alignment=32):
    # Tensor entries: name, dimensions, ggml type, relative offset, raw bytes.
    if tensors is None:
        tensors = [("a", (1,), 0, 0, b"\0" * 4)]
    raw = b"GGUF" + struct.pack("<IQQ", version, len(tensors), len(metadata))
    for name, kind, value in metadata:
        raw += string(name) + struct.pack("<I", kind) + value
    for name, shape, kind, offset, _ in tensors:
        raw += string(name) + struct.pack("<I", len(shape))
        raw += b"".join(struct.pack("<Q", d) for d in shape) + struct.pack("<IQ", kind, offset)
    raw += b"\0" * ((-len(raw)) % alignment)
    start = len(raw)
    for _, _, _, offset, data in tensors:
        if start + offset + len(data) > len(raw):
            raw += b"\0" * (start + offset + len(data) - len(raw))
        raw = raw[:start + offset] + data + raw[start + offset + len(data):]
    path.write_bytes(raw)
    return path


class Regressions(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.a, self.b = self.root / "a.safetensors", self.root / "b.safetensors"

    def cli(self, *args):
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = main(list(map(str, args)))
        return code, json.loads(stdout.getvalue()), stderr.getvalue()

    def test_valid_scalar_empty_and_unsorted(self):
        for header, data in [({"scalar": info(shape=[])}, b"1234"),
                             ({"empty": info(shape=[0], offsets=[0, 0])}, b""),
                             ({"b": info(offsets=[4, 8]), "a": info()}, b"12345678"),
                             ({}, b"")]:
            with self.subTest(header=header):
                write_st(self.a, header, data)
                self.assertEqual(_scan_file(self.a)["analysis_status"], "complete")

    def test_invalid_safetensors_matrix(self):
        cases = [({"a": info(offsets=[100, 104])}, b"1234"),
                 ({"a": info(shape=[16], offsets=[0, 64])}, b"1234"),
                 ({"a": info(shape=[-1])}, b"1234"),
                 ({"a": info(), "b": info()}, b"1234"),
                 ({"a": info()}, b"1234%PDF-hidden"),
                 ({"a": info(offsets=[4, 8])}, b"12345678"),
                 ({"a": info(offsets=[4, 0])}, b"1234"),
                 ({"a": info(shape=[True])}, b"1234"),
                 ({"a": info(offsets=[False, 4])}, b"1234"),
                 ({"__metadata__": {"bad": 1}}, b""),
                 ({"a": []}, b""), ({"a": info(shape=[1.0])}, b"1234")]
        for header, data in cases:
            with self.subTest(header=header):
                write_st(self.a, header, data)
                code, results, _ = self.cli("scan", self.a, "--json")
                self.assertEqual(code, 2)
                self.assertEqual(results[0]["structural_status"], "invalid")
                self.assertEqual(results[0]["tensors_scanned"], 0)

    def test_duplicate_json_keys_and_header_schema(self):
        for raw in (b'{"a":{},"a":{}}', b'{"a":{"dtype":"F32","dtype":"U8"}}', b'[]', b' {}', b'\xff'):
            with self.subTest(raw=raw):
                write_st(self.a, {}, raw_header=raw)
                self.assertEqual(self.cli("scan", self.a, "--json")[0], 2)

    def test_unknown_dtype_is_unsupported(self):
        write_st(self.a, {"a": info(dtype="F4")}, b"1234")
        self.assertEqual(_scan_file(self.a)["structural_status"], "unsupported")

    def test_header_budget(self):
        write_st(self.a, {"a": info()}, b"1234")
        result = _scan_file(self.a, max_header_bytes=8)
        self.assertEqual(result["errors"][0]["code"], "resource_limit")
        self.assertEqual(result["analysis_status"], "failed")

    def test_gguf_all_scalar_metadata_types_and_arrays(self):
        formats = {0: ("B", 1), 1: ("b", -1), 2: ("H", 1000), 3: ("h", -1000),
                   4: ("I", 70000), 5: ("i", -70000), 6: ("f", 1.5), 7: ("?", True),
                   10: ("Q", 2**40), 11: ("q", -2**40), 12: ("d", 1.5)}
        metadata = [(str(k), k, struct.pack("<" + fmt, v)) for k, (fmt, v) in formats.items()]
        metadata += [("text", 8, string("hello")), ("array", 9, struct.pack("<IQ3H", 2, 3, 1, 2, 3))]
        write_gguf(self.a, metadata=metadata)
        parsed = parse_file(self.a)
        self.assertEqual(parsed.metadata["4"], 70000)
        self.assertEqual(parsed.metadata["7"], True)
        self.assertEqual(parsed.metadata["array"], [1, 2, 3])
        self.assertEqual(parsed.tensors[0].nbytes, 4)

    def test_gguf_versions(self):
        for version in (2, 3):
            write_gguf(self.a, version=version)
            self.assertEqual(len(parse_file(self.a).tensors), 1)
        for version in (1, 4, 0x03000000):
            write_gguf(self.a, version=version)
            with self.assertRaises(UnsupportedFormat):
                parse_file(self.a)

    def test_gguf_unsorted_offsets_and_padding(self):
        write_gguf(self.a, tensors=[("b", (1,), 0, 32, b"5678"), ("a", (1,), 0, 0, b"1234")])
        parsed = parse_file(self.a)
        self.assertEqual([t.nbytes for t in parsed.tensors], [4, 4])
        self.assertEqual([t.read() for t in parsed.tensors], [b"5678", b"1234"])
        self.assertTrue(any(size == 28 for _, size in parsed.non_tensor_ranges))

    def test_gguf_bad_alignment_overlap_and_dimensions(self):
        for alignment in (0, 3):
            write_gguf(self.a, metadata=[("general.alignment", 4, struct.pack("<I", alignment))])
            with self.assertRaises(ValueError):
                parse_file(self.a)
        cases = [[("a", (1,), 0, 0, b"1234"), ("b", (1,), 0, 0, b"1234")],
                 [("a", (1,), 0, 1, b"1234")], [("a", (0,), 0, 0, b"")],
                 [("a", (31,), 2, 0, b"\0" * 18)],
                 [("a", (1,), 0, 0, b"1234"), ("a", (1,), 0, 32, b"1234")]]
        for tensors in cases:
            with self.subTest(tensors=tensors):
                write_gguf(self.a, tensors=tensors)
                with self.assertRaises(ValueError):
                    parse_file(self.a)

    def test_gguf_all_supported_block_sizes(self):
        layouts = {2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24), 8: (32, 34),
                   9: (32, 36), 10: (256, 84), 11: (256, 110), 12: (256, 144),
                   13: (256, 176), 14: (256, 210), 15: (256, 292)}
        for kind, (block, size) in layouts.items():
            with self.subTest(kind=kind):
                write_gguf(self.a, tensors=[("a", (block, 2), kind, 0, b"\0" * (2 * size))])
                tensor = parse_file(self.a).tensors[0]
                self.assertEqual(tensor.nbytes, 2 * size)
                self.assertTrue(diff_tensor_bytes(tensor, tensor, chunk_bytes=7).identical)

    def test_gguf_truncation_and_resource_limits(self):
        write_gguf(self.a)
        self.a.write_bytes(self.a.read_bytes()[:-1])
        with self.assertRaises(ValueError):
            parse_file(self.a)
        self.a.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 2**60, 0))
        with self.assertRaises(ResourceLimit):
            parse_file(self.a)
        nested = struct.pack("<IQ", 9, 1) * 10 + struct.pack("<IQ", 0, 0)
        write_gguf(self.a, metadata=[("nested", 9, nested)])
        with self.assertRaises(ResourceLimit):
            parse_file(self.a)
        write_gguf(self.a, tensors=[("a", (1,), 999, 0, b"1234")])
        with self.assertRaises(UnsupportedFormat):
            parse_file(self.a)

    def test_truncated_tensor_read_after_validation(self):
        write_st(self.a, {"a": info()}, b"1234")
        tensor = parse_file(self.a).tensors[0]
        self.a.write_bytes(b"")
        with self.assertRaises(ValueError):
            tensor.read()

    def test_exact_reference_changes_and_name_sets(self):
        write_st(self.a, {"a": info()}, b"1234")
        for header, raw in [({}, b""), ({"renamed": info()}, b"1234"),
                            ({"a": info(shape=[2], offsets=[0, 8])}, b"12345678"),
                            ({"a": info(dtype="I32")}, b"1234"),
                            ({"a": info()}, b"1235"), ({"a": info()}, b"5678")]:
            with self.subTest(header=header, raw=raw):
                write_st(self.b, header, raw)
                code, result, _ = self.cli("diff", self.a, self.b, "--json")
                self.assertEqual(code, 1)
                self.assertEqual(result["integrity_status"], "different")
        self.b.write_bytes(self.a.read_bytes())
        self.assertEqual(self.cli("diff", self.a, self.b, "--json")[0], 0)

    def test_one_bit_change_is_integrity_mismatch(self):
        write_st(self.a, {"a": info()}, b"\0" * 4)
        write_st(self.b, {"a": info()}, b"\1\0\0\0")
        result = _scan_file(self.b, reference_path=self.a)
        self.assertEqual(result["integrity_status"], "different")
        self.assertEqual(result["reports"][0].diff.byte_column_diff_fraction, [1, 0, 0, 0])

    def test_one_ulp_is_not_proof_of_payload(self):
        values = np.linspace(1, 2, 128, dtype="<f4")
        write_st(self.a, {"a": info(shape=[128], offsets=[0, 512])}, values.tobytes())
        write_st(self.b, {"a": info(shape=[128], offsets=[0, 512])}, (values.view("<u4") + 1).tobytes())
        report = _scan_file(self.b, reference_path=self.a)["reports"][0]
        self.assertIn("benign", report.diff.reason)
        self.assertFalse(report.diff.identical)

    def test_metadata_and_reserialization_policies(self):
        write_st(self.a, {"a": info(), "__metadata__": {"source": "a"}}, b"1234")
        write_st(self.b, {"__metadata__": {"source": "b"}, "a": info()}, b"1234")
        strict = _scan_file(self.b, reference_path=self.a)
        self.assertEqual(strict["integrity_status"], "different")
        self.assertFalse(strict["metadata_matches_reference"])
        relaxed = _scan_file(self.b, reference_path=self.a, integrity_policy="tensors")
        self.assertEqual(relaxed["integrity_status"], "identical")
        self.assertFalse(relaxed["policy_violation"])

    def test_packed_reference_changes(self):
        write_gguf(self.a, tensors=[("a", (32,), 2, 0, b"\0" * 18)])
        write_gguf(self.b, tensors=[("a", (32,), 2, 0, b"\0" * 17 + b"\1")])
        result = _scan_file(self.b, reference_path=self.a)
        self.assertEqual(result["integrity_status"], "different")
        self.assertFalse(result["reports"][0].diff.identical)

    def test_signatures_after_many_rejected_prefixes(self):
        raw = (b"\x1f\x8b\xff\xffxxxx" * 20) + gzip.compress(b"harmless test content", mtime=0)
        hits = scan_magic_bytes(raw, None, "")
        self.assertEqual([h.offset for h in hits if h.label == "GZIP archive"], [160])

    def test_chunk_boundary_all_streams_and_physical_offsets(self):
        signature = b"%PDF-1.7 harmless"
        for lanes, width in [(0, 1), (1, 4), (2, 4)]:
            for start in (0, 1, 7, 8, 9, 15, 16, 31, 32, 63):
                with self.subTest(lanes=lanes, start=start):
                    stream = b"x" * start + signature + b"x" * 20
                    if lanes:
                        stream += b"x" * ((-len(stream)) % lanes)
                        arr = np.full((len(stream) // lanes, width), 120, dtype=np.uint8)
                        arr[:, :lanes] = np.frombuffer(stream, dtype=np.uint8).reshape(-1, lanes)
                        raw = arr.tobytes()
                    else:
                        raw = stream
                    tensor = TensorRef("a", "U8" if width == 1 else "F32", (len(raw) // width,), 0, len(raw), self.a)
                    self.a.write_bytes(raw)
                    report = analyze_tensor(tensor, chunk_bytes=32)
                    label = {0: "raw bytes", 1: "low byte of each element", 2: "low two bytes of each element"}[lanes]
                    hits = [h for h in report.magic_hits if h.label == "PDF" and h.stream == label]
                    self.assertEqual([h.offset for h in hits], [start])
                    expected = start if not lanes else start // lanes * width + start % lanes
                    self.assertEqual(hits[0].file_offset, expected)

    def test_histogram_experimental_and_sample_size(self):
        raw = bytes(range(256)) * 8
        self.a.write_bytes(raw)
        tensor = TensorRef("a", "U8", (len(raw),), 0, len(raw), self.a)
        self.assertFalse(analyze_tensor(tensor).suspicious)
        self.assertTrue(analyze_tensor(tensor, experimental_histogram=True).histogram.suspicious)
        tensor.nbytes = 256
        self.assertFalse(analyze_tensor(tensor, experimental_histogram=True).histogram.suspicious)

    def test_budget_and_finding_limits_are_partial(self):
        write_st(self.a, {"a": info()}, b"1234")
        code, result, _ = self.cli("scan", self.a, "--json", "--max-bytes", 1)
        self.assertEqual(code, 2)
        self.assertEqual(result[0]["analysis_status"], "partial")
        with patch("weightscan.analysis.time.monotonic", side_effect=[0, 1]):
            self.assertEqual(_scan_file(self.a, max_seconds=.1)["errors"][0]["code"], "resource_limit")
        raw = b"%PDF-" * 101
        write_st(self.a, {"a": info(dtype="U8", shape=[len(raw)], offsets=[0, len(raw)])}, raw)
        self.assertEqual(self.cli("scan", self.a, "--json")[0], 2)

    def test_cli_failure_contract_and_error_precedence(self):
        write_st(self.a, {"a": info()}, b"1234")
        missing = self.root / "absent"
        code, results, stderr = self.cli("scan", self.a, missing, "--json")
        self.assertEqual(code, 2)
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0]["analysis_status"], "complete")
        self.assertTrue(results[1]["errors"])
        self.assertEqual(stderr, "")
        code, result, _ = self.cli("diff", missing, self.a, "--json")
        self.assertEqual(code, 2)
        self.assertEqual(result["integrity_status"], "incomplete")
        self.assertEqual(result["errors"][0]["phase"], "reference")

    def test_expected_hash_and_exploratory_policy(self):
        write_st(self.a, {"a": info()}, b"1234")
        write_st(self.b, {"a": info()}, b"5678")
        self.assertEqual(self.cli("scan", self.a, "--json", "--expected-sha256", "0" * 64)[0], 1)
        self.assertEqual(self.cli("diff", self.a, self.b, "--json", "--exploratory")[0], 0)

    def test_terminal_names_escaped_and_mismatch_in_json(self):
        write_st(self.a, {"a\x1b[2J": info()}, b"1234")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            main(["scan", str(self.a), "--verbose"])
        self.assertNotIn("\x1b", out.getvalue())
        write_st(self.b, {"a\x1b[2J": info(shape=[1, 1])}, b"1234")
        value = _to_jsonable(_scan_file(self.b, reference_path=self.a))
        self.assertTrue(value["tensors"][0]["reference_diff"]["shape_or_dtype_mismatch"])

    def test_full_float_fields_and_changed_locations(self):
        for dtype, fmt, mantissa, width in (("F16", "H", 10, 2), ("BF16", "H", 7, 2),
                                          ("F32", "I", 23, 4), ("F64", "Q", 52, 8)):
            with self.subTest(dtype=dtype):
                # Change the lowest exponent bit, which is outside the top byte for F32/F64.
                write_st(self.a, {"a": info(dtype=dtype, offsets=[0, width])}, bytes(width))
                write_st(self.b, {"a": info(dtype=dtype, offsets=[0, width])}, struct.pack("<" + fmt, 1 << mantissa))
                diff = _scan_file(self.b, reference_path=self.a)["reports"][0].diff
                self.assertEqual(diff.changed_bytes, 1)
                self.assertEqual(diff.changed_elements, 1)
                self.assertEqual(diff.first_changed_byte, mantissa // 8)
                self.assertEqual(diff.last_changed_byte, mantissa // 8)
                self.assertEqual(diff.float_field_diff_fraction, {"sign": 0, "exponent": 1, "mantissa": 0})

    def test_all_truncated_prefixes_are_rejected(self):
        for writer in (lambda: write_st(self.a, {"a": info()}, b"1234"), lambda: write_gguf(self.a)):
            writer()
            content = self.a.read_bytes()
            for n in range(len(content)):
                with self.subTest(length=n):
                    self.b.write_bytes(content[:n])
                    result = _scan_file(self.b)
                    self.assertNotEqual(result["analysis_status"], "complete")

    def test_bounded_pe_without_dos_stub_and_real_zip(self):
        import bz2
        import zipfile
        pe = bytearray(128)
        pe[:2] = b"MZ"
        pe[60:64] = struct.pack("<I", 64)
        pe[64:68] = b"PE\0\0"
        pe[68:72] = struct.pack("<HH", 0x8664, 1)
        content = io.BytesIO()
        with zipfile.ZipFile(content, "w") as archive:
            archive.writestr("test.txt", "harmless")
        for raw, label in ((bytes(pe), "PE/DOS executable (MZ)"), (content.getvalue(), "ZIP archive"),
                           (bz2.compress(b""), "BZIP2 archive")):
            self.assertTrue(any(h.label == label for h in scan_magic_bytes(raw, None, "")))

    def test_name_sets_and_metadata_only_diffs(self):
        write_st(self.a, {"a": info()}, b"1234")
        write_st(self.b, {"b": info()}, b"1234")
        result = _scan_file(self.b, reference_path=self.a)
        self.assertEqual(result["missing_from_reference"], ["b"])
        self.assertEqual(result["missing_from_candidate"], ["a"])
        self.assertEqual(result["comparison_coverage"], {"matched": 0, "candidate": 1, "reference": 1})


    def test_analysis_never_calls_whole_tensor_read(self):
        write_st(self.a, {"a": info()}, b"1234")
        tensor = parse_file(self.a).tensors[0]
        with patch.object(TensorRef, "read", side_effect=AssertionError("whole tensor read")):
            self.assertTrue(analyze_tensor(tensor, True, tensor, chunk_bytes=4).diff.identical)

    def test_changed_file_during_scan_is_incomplete(self):
        write_st(self.a, {"a": info()}, b"1234")
        with patch("weightscan.cli._stat_identity", side_effect=[(1,), (2,)]):
            result = _scan_file(self.a)
        self.assertEqual(result["analysis_status"], "partial")


if __name__ == "__main__":
    unittest.main()

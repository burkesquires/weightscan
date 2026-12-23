"""Empirical check: does the tool actually distinguish clean from tampered?

Run directly with `python3 tests/test_detection.py`, or with pytest if installed
(functions are named test_* for that reason).

Also serves as the documented record of the negative result: test_bit_depth_curve_
does_not_discriminate_unquantized_floats fails the tool's *original* hypothesis on
purpose, to keep that finding checked-in rather than just asserted in a docstring.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from weightscan.analysis import analyze_tensor, bit_depth_curve
from weightscan.formats import sniff_and_iter
from tests.make_fixtures import build as build_fixtures


def _index(path):
    return {t.name: t for t in sniff_and_iter(path)}


def _scan(path, reference_index=None):
    reports = {}
    for name, t in _index(path).items():
        ref = reference_index.get(name) if reference_index else None
        reports[name] = analyze_tensor(t, verbose_curve=True, reference=ref, experimental_histogram=True)
    return reports


def test_clean_model_is_not_flagged():
    clean_path, _, _ = build_fixtures()
    reports = _scan(clean_path)
    suspicious = {n: r for n, r in reports.items() if r.suspicious}
    assert not suspicious, f"false positive: clean model flagged {list(suspicious)}"
    assert reports["embed.weight"].histogram is not None
    assert not reports["embed.weight"].histogram.suspicious


def test_magic_byte_substitution_is_flagged():
    _, poisoned_path, _ = build_fixtures()
    reports = _scan(poisoned_path)
    target = reports["layer1.weight"]
    assert target.suspicious
    assert target.magic_hits, "magic-byte scan missed the embedded ELF header"
    assert any(h.label == "ELF executable" for h in target.magic_hits)
    for name in ("layer1.bias", "layer2.weight", "layer2.bias", "embed.weight"):
        assert not reports[name].suspicious, f"false positive on untouched tensor {name}"


def test_quantized_substitution_is_flagged_by_histogram():
    _, _, poisoned_quant_path = build_fixtures()
    reports = _scan(poisoned_quant_path)
    target = reports["embed.weight"]
    assert target.suspicious
    assert target.histogram is not None and target.histogram.suspicious, (
        f"histogram anomaly missed a uniformly-random int8 tensor "
        f"(entropy ratio was {target.histogram.entropy_ratio if target.histogram else 'n/a'})"
    )
    for name in ("layer1.weight", "layer1.bias", "layer2.weight", "layer2.bias"):
        assert not reports[name].suspicious, f"false positive on untouched tensor {name}"


def test_reference_diff_catches_what_magic_scan_would_miss():
    """The realistic scenario: no magic bytes (attacker encrypted/compressed the
    payload) but you DO have a trusted copy of the same checkpoint to compare
    against. This should catch it even with the ELF header edited out."""
    clean_path, poisoned_path, _ = build_fixtures(include_header=False)
    ref_index = _index(clean_path)
    reports = _scan(poisoned_path, reference_index=ref_index)
    target = reports["layer1.weight"]
    assert not any(h.label == "ELF executable" for h in target.magic_hits)
    assert target.diff is not None
    assert target.diff.suspicious, f"reference diff missed it: {target.diff.reason}"
    assert target.diff.byte_column_diff_fraction[0] > 0.9   # LSB: changed almost everywhere
    assert target.diff.byte_column_diff_fraction[-1] < 0.01  # sign+exponent byte: untouched
    for name in ("layer1.bias", "layer2.weight", "layer2.bias", "embed.weight"):
        assert not reports[name].diff.suspicious, f"false positive on untouched tensor {name}"


def test_bit_depth_curve_does_not_discriminate_unquantized_floats():
    """Documents the negative result rather than hiding it: a clean float32 tensor
    and one with its two lowest bytes per element replaced by random data produce
    near-identical entropy curves. This is why bit_depth_curve is descriptive only
    and never sets `suspicious` -- see analysis.py's module docstring."""
    clean_path, poisoned_path, _ = build_fixtures()
    clean_t = _index(clean_path)["layer1.weight"]
    poisoned_t = _index(poisoned_path)["layer1.weight"]
    clean_curve = bit_depth_curve(clean_t, clean_t.read())
    poisoned_curve = bit_depth_curve(poisoned_t, poisoned_t.read())
    # Through k=16 (2 full bytes -- exactly what we substituted) the curves should
    # still be nearly indistinguishable, confirming the tampering is invisible to
    # this metric even though we know, by construction, it's there.
    for cp, pp in zip(clean_curve.curve, poisoned_curve.curve):
        if cp.k > 16:
            break
        assert abs(cp.entropy_ratio - pp.entropy_ratio) < 0.01, (
            f"k={cp.k}: expected curves to be indistinguishable (they weren't -- "
            f"if this starts failing, the negative result may no longer hold and "
            f"the README/docstring claims should be revisited)"
        )


def load_tests(loader, tests, pattern):
    import unittest
    return unittest.TestSuite(unittest.FunctionTestCase(value) for name, value in sorted(globals().items())
                              if name.startswith("test_") and callable(value))


if __name__ == "__main__":
    tests = [
        test_clean_model_is_not_flagged,
        test_magic_byte_substitution_is_flagged,
        test_quantized_substitution_is_flagged_by_histogram,
        test_reference_diff_catches_what_magic_scan_would_miss,
        test_bit_depth_curve_does_not_discriminate_unquantized_floats,
    ]
    for t in tests:
        t()
        print(f"PASS: {t.__name__}")

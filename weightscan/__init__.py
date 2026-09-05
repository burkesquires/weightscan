"""weightscan: statistical steganalysis for neural network weight files.

Detects two things pickle/format scanners (picklescan, modelscan) don't look for:

1. Whole-byte payload substitution (EvilModel-style): a magic-byte scan across the
   reconstructed low-order-byte stream of each tensor's raw values.
2. Bit-depth anomalies: for float tensors, an attacker who overwrites more mantissa
   bits than natural training noise would ever touch leaves a detectable signature
   -- the "uniform-random-looking" region of the bit-depth curve extends deeper than
   it should. See ANALYSIS.md / README for the statistical argument and its limits.

This tool proves absence of *these specific, checkable* patterns. It does not and
cannot prove a model is safe to run -- see the README's limitations section.
"""

__version__ = "0.1.0"

"""Matching: fractional Hamming distance between two PUF codes."""
from __future__ import annotations

import numpy as np


def fractional_hd(code_a, mask_a, code_b, mask_b):
    """Fraction of differing bits over the jointly-reliable region.

    Returns (hd, n_bits). hd is in [0, 1]; ~0 for the same object, ~0.5 for
    independent objects. n_bits is how many bits were actually compared.
    """
    m = np.logical_and(mask_a.astype(bool), mask_b.astype(bool))
    n = int(m.sum())
    if n == 0:
        return 1.0, 0
    diff = np.logical_and(code_a != code_b, m)
    return float(diff.sum()) / n, n


def decide(hd: float, threshold: float = 0.36) -> bool:
    """True => genuine (same physical object)."""
    return hd < threshold

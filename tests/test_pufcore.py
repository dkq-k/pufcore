"""Tests for pufcore. Run with pytest, or directly:  python tests/test_pufcore.py"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

from pufcore import PUFRecognizer, synth, evaluate, fractional_hd


def test_genuine_recapture_matches():
    rec = PUFRecognizer()
    base = synth.make_puf(42)
    t = rec.enroll(base)
    probe = synth.capture(base, seed=3, shift=(4, -3), rot=1.5, blur=1.0, noise=0.05)
    res = rec.verify(probe, t)
    assert res["genuine"] is True
    assert res["hd"] < 0.36


def test_impostor_does_not_match():
    rec = PUFRecognizer()
    t = rec.enroll(synth.make_puf(42))
    other = synth.make_puf(99)
    res = rec.verify(other, t)
    assert res["genuine"] is False
    assert res["hd"] > 0.40


def test_enrollment_is_deterministic():
    rec = PUFRecognizer()
    img = synth.make_puf(7)
    a = rec.enroll(img)
    b = rec.enroll(img)
    assert np.array_equal(a.code, b.code)
    assert np.array_equal(a.mask, b.mask)


def test_impostor_hd_near_half():
    rec = PUFRecognizer()
    a = rec.enroll(synth.make_puf(1))
    b = rec.enroll(synth.make_puf(2))
    hd, n = fractional_hd(a.code, a.mask, b.code, b.mask)
    assert n > 1000
    assert 0.42 < hd < 0.58  # independent codes are ~50% different


def test_benchmark_separates():
    r = evaluate.run(n_objects=20, n_probes=4, seed=5)
    assert r["decidability"] > 3.0
    assert r["genuine_max"] < r["impostor_min"]   # perfectly separable here
    assert r["eer"] < 0.02


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS  {fn.__name__}")
    print(f"\n{len(fns)} tests passed")

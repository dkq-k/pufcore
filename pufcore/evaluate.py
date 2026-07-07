"""Benchmark the recognizer: genuine vs impostor separation, d', EER, FAR/FRR.

This is what proves the algorithm actually works. We enroll many distinct
synthetic PUFs, then:
  * genuine  : verify noisy re-captures of the *same* object
  * impostor : compare codes of *different* objects
A usable biometric-style system needs the two Hamming-distance distributions to
be well separated (genuine near 0, impostor near 0.5).
"""
from __future__ import annotations

import numpy as np

from .pipeline import PUFRecognizer
from .matcher import fractional_hd
from . import synth


def _decidability(g, im):
    g, im = np.asarray(g), np.asarray(im)
    return abs(g.mean() - im.mean()) / np.sqrt((g.var() + im.var()) / 2 + 1e-12)


def _eer(genuine, impostor):
    g, im = np.asarray(genuine), np.asarray(impostor)
    best = (1.0, 0.5)
    for t in np.linspace(0.05, 0.5, 91):
        frr = float((g >= t).mean())        # genuine rejected
        far = float((im < t).mean())         # impostor accepted
        if abs(far - frr) < best[0]:
            best = (abs(far - frr), t, far, frr)
    return {"eer": (best[2] + best[3]) / 2, "eer_threshold": best[1]}


def run(n_objects=40, n_probes=6, size=128, seed=0, threshold=0.36, verbose=False):
    rec = PUFRecognizer(size=size)
    rng = np.random.default_rng(seed)

    templates = [rec.enroll(synth.make_puf(1000 + i, size), meta={"id": i})
                 for i in range(n_objects)]

    genuine = []
    for i in range(n_objects):
        base = synth.make_puf(1000 + i, size)
        for _ in range(n_probes):
            cap = synth.capture(
                base,
                seed=int(rng.integers(1 << 30)),
                shift=(int(rng.integers(-5, 6)), int(rng.integers(-5, 6))),
                rot=float(rng.uniform(-2.5, 2.5)),
                blur=float(rng.uniform(0.6, 1.3)),
                noise=float(rng.uniform(0.02, 0.06)),
                gamma=float(rng.uniform(0.8, 1.25)),
                contrast=float(rng.uniform(0.85, 1.2)),
            )
            genuine.append(rec.verify(cap, templates[i], threshold)["hd"])
        if verbose:
            print(f"  enrolled+probed object {i + 1}/{n_objects}", end="\r")

    impostor = []
    for i in range(n_objects):
        for j in range(i + 1, n_objects):
            hd, _ = fractional_hd(templates[i].code, templates[i].mask,
                                  templates[j].code, templates[j].mask)
            impostor.append(hd)

    g, im = np.asarray(genuine), np.asarray(impostor)
    report = {
        "n_objects": n_objects,
        "n_genuine": len(g),
        "n_impostor": len(im),
        "code_bits": int(len(templates[0].code)),
        "genuine_mean": float(g.mean()),
        "genuine_std": float(g.std()),
        "genuine_max": float(g.max()),
        "impostor_mean": float(im.mean()),
        "impostor_std": float(im.std()),
        "impostor_min": float(im.min()),
        "decidability": float(_decidability(g, im)),
        "far_at_threshold": float((im < threshold).mean()),
        "frr_at_threshold": float((g >= threshold).mean()),
        "threshold": threshold,
        "_genuine": g,
        "_impostor": im,
    }
    report.update(_eer(g, im))
    return report


def format_report(r) -> str:
    return (
        "PUF recognition benchmark\n"
        "-------------------------\n"
        f"objects            : {r['n_objects']}\n"
        f"code length        : {r['code_bits']} bits\n"
        f"genuine comparisons: {r['n_genuine']}  (same object, noisy re-capture)\n"
        f"impostor compares  : {r['n_impostor']}  (different objects)\n\n"
        f"genuine  HD        : {r['genuine_mean']:.4f} ± {r['genuine_std']:.4f}  (max {r['genuine_max']:.4f})\n"
        f"impostor HD        : {r['impostor_mean']:.4f} ± {r['impostor_std']:.4f}  (min {r['impostor_min']:.4f})\n"
        f"decidability d'    : {r['decidability']:.2f}\n"
        f"EER                : {r['eer'] * 100:.3f}%  (@ HD {r['eer_threshold']:.3f})\n"
        f"@ threshold {r['threshold']:.2f}   FAR {r['far_at_threshold'] * 100:.3f}%  |  FRR {r['frr_at_threshold'] * 100:.3f}%\n"
    )

"""Translation alignment via phase correlation.

A hand-held re-photograph of the same PUF is shifted by a few pixels. Phase
correlation recovers that integer shift from the cross-power spectrum so the
probe and the enrolled template line up before coding. This keeps the genuine
Hamming distance low without storing anything but the normalized template.
"""
from __future__ import annotations

import numpy as np


def phase_shift(template: np.ndarray, probe: np.ndarray):
    """Estimate (dy, dx) that best shifts `probe` onto `template`."""
    fa = np.fft.fft2(template)
    fb = np.fft.fft2(probe)
    cross = fa * np.conj(fb)
    cross /= np.abs(cross) + 1e-9
    corr = np.fft.ifft2(cross).real
    peak = np.unravel_index(int(np.argmax(corr)), corr.shape)
    dy, dx = peak
    h, w = template.shape
    if dy > h // 2:
        dy -= h
    if dx > w // 2:
        dx -= w
    return int(dy), int(dx)


def align(probe: np.ndarray, template: np.ndarray):
    """Return (aligned_probe, (dy, dx))."""
    dy, dx = phase_shift(template, probe)
    return np.roll(probe, (dy, dx), axis=(0, 1)), (dy, dx)

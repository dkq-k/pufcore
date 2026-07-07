"""Synthetic optical-PUF generator + camera-capture simulator.

A real deployment feeds *camera images* of a physical random structure (laser
speckle, randomly dispersed fibers/flakes, etc.) into the same pipeline. To
develop and benchmark the algorithm without a scanner, we synthesize
speckle-like textures (band-limited noise) and simulate the perturbations a
phone camera introduces on re-capture: shift, small rotation, blur, sensor
noise, gamma and contrast changes.
"""
from __future__ import annotations

import numpy as np

from .preprocess import IMG_SIZE, gaussian_blur


def make_puf(seed: int, size: int = IMG_SIZE, corr: float = 2.0) -> np.ndarray:
    """A unique speckle-like PUF texture in [0, 1]. `corr` sets grain size."""
    rng = np.random.default_rng(seed)
    field = gaussian_blur(rng.standard_normal((size, size)), sigma=corr)
    field -= field.min()
    field /= field.max() + 1e-9
    return field


def _rotate(img: np.ndarray, deg: float) -> np.ndarray:
    """Bilinear rotation about the image center (numpy-only)."""
    if abs(deg) < 1e-6:
        return img.copy()
    h, w = img.shape
    th = np.deg2rad(deg)
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    yy, xx = np.mgrid[0:h, 0:w]
    xr = np.cos(th) * (xx - cx) + np.sin(th) * (yy - cy) + cx
    yr = -np.sin(th) * (xx - cx) + np.cos(th) * (yy - cy) + cy
    x0 = np.floor(xr).astype(int)
    y0 = np.floor(yr).astype(int)
    x1, y1 = x0 + 1, y0 + 1
    valid = (x0 >= 0) & (x1 < w) & (y0 >= 0) & (y1 < h)
    wx, wy = xr - x0, yr - y0
    x0c, x1c = np.clip(x0, 0, w - 1), np.clip(x1, 0, w - 1)
    y0c, y1c = np.clip(y0, 0, h - 1), np.clip(y1, 0, h - 1)
    val = (img[y0c, x0c] * (1 - wx) * (1 - wy) + img[y0c, x1c] * wx * (1 - wy)
           + img[y1c, x0c] * (1 - wx) * wy + img[y1c, x1c] * wx * wy)
    out = np.zeros_like(img)
    out[valid] = val[valid]
    # fill the small invalid border with the mean to avoid hard edges
    out[~valid] = img.mean()
    return out


def capture(img, seed=0, shift=(0, 0), rot=0.0, blur=0.8,
            noise=0.03, gamma=1.0, contrast=1.0) -> np.ndarray:
    """Simulate re-photographing `img` under the given perturbations."""
    rng = np.random.default_rng(seed)
    x = _rotate(img, rot)
    x = np.roll(x, shift, axis=(0, 1))
    if blur > 0:
        x = gaussian_blur(x, sigma=blur)
    x = np.clip(x, 0, 1) ** gamma
    x = (x - 0.5) * contrast + 0.5
    x = x + rng.normal(0.0, noise, x.shape)
    return np.clip(x, 0.0, 1.0)

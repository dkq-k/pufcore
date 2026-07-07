"""Image preprocessing: load, resize, illumination-normalize.

A physical PUF is imaged under varying lighting/exposure. Before feature
extraction we remove the low-frequency illumination component (high-pass) and
z-score normalize so that the phase code depends on the *texture*, not on how
the photo was lit.
"""
from __future__ import annotations

import numpy as np

IMG_SIZE = 128


def gaussian_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    """Frequency-domain Gaussian blur (separable, exact, no external deps)."""
    if sigma <= 0:
        return img.astype(np.float64, copy=True)
    n0, n1 = img.shape
    fy = np.fft.fftfreq(n0)[:, None]
    fx = np.fft.fftfreq(n1)[None, :]
    g = np.exp(-2.0 * (np.pi * sigma) ** 2 * (fx ** 2 + fy ** 2))
    return np.fft.ifft2(np.fft.fft2(img) * g).real


def _resize(img: np.ndarray, size: int) -> np.ndarray:
    if img.shape == (size, size):
        return img.astype(np.float64, copy=False)
    from PIL import Image  # local import keeps numpy-only paths dependency-light
    arr = np.clip(img, 0.0, 1.0)
    pil = Image.fromarray((arr * 255).astype(np.uint8)).resize((size, size), Image.BILINEAR)
    return np.asarray(pil, dtype=np.float64) / 255.0


def load_gray(path: str, size: int = IMG_SIZE) -> np.ndarray:
    """Load an image file as a float grayscale array in [0, 1]."""
    from PIL import Image
    pil = Image.open(path).convert("L").resize((size, size), Image.BILINEAR)
    return np.asarray(pil, dtype=np.float64) / 255.0


def normalize(img: np.ndarray, size: int = IMG_SIZE) -> np.ndarray:
    """Resize to (size, size), high-pass to kill illumination, then z-score."""
    img = _resize(img, size)
    low = gaussian_blur(img, sigma=size / 8.0)
    hp = img - low
    hp = hp - hp.mean()
    std = float(hp.std())
    if std > 1e-8:
        hp = hp / std
    return hp

"""Log-Gabor phase coding — the core PUF feature extractor.

This is the same family of algorithm used in iris recognition (Daugman): the
normalized image is convolved with a bank of complex log-Gabor filters at
several scales and orientations. At each sample point the *phase quadrant* of
the complex response is quantized to 2 bits (sign of the real and imaginary
parts). The result is a high-entropy binary "PUF code".

Phase (rather than magnitude) is used because it is remarkably stable to
contrast/illumination changes while still capturing the unique micro-structure
of the physical pattern. A reliability mask flags samples whose response
magnitude is too weak to trust.
"""
from __future__ import annotations

import numpy as np

from .preprocess import IMG_SIZE


def _polar_grids(shape):
    rows, cols = shape
    y = (np.arange(rows) - rows // 2) / rows
    x = (np.arange(cols) - cols // 2) / cols
    xg, yg = np.meshgrid(x, y)
    radius = np.fft.ifftshift(np.sqrt(xg ** 2 + yg ** 2))
    radius[0, 0] = 1.0  # avoid log(0) at the DC term
    theta = np.fft.ifftshift(np.arctan2(-yg, xg))
    return radius, np.sin(theta), np.cos(theta)


def loggabor_bank(shape, nscale=4, norient=6, min_wavelength=4,
                  mult=1.9, sigma_onf=0.55, dtheta_sigma=1.3):
    """Build a list of frequency-domain log-Gabor filters (nscale*norient)."""
    radius, sintheta, costheta = _polar_grids(shape)
    theta_sigma = np.pi / norient / dtheta_sigma
    filters = []
    for s in range(nscale):
        wavelength = min_wavelength * mult ** s
        fo = 1.0 / wavelength
        log_gabor = np.exp(-(np.log(radius / fo) ** 2) / (2 * np.log(sigma_onf) ** 2))
        log_gabor[0, 0] = 0.0  # remove DC
        for o in range(norient):
            angle = o * np.pi / norient
            ds = sintheta * np.cos(angle) - costheta * np.sin(angle)
            dc = costheta * np.cos(angle) + sintheta * np.sin(angle)
            dtheta = np.abs(np.arctan2(ds, dc))
            spread = np.exp(-(dtheta ** 2) / (2 * theta_sigma ** 2))
            filters.append(log_gabor * spread)
    return filters


def gabor_code(img_norm, filters=None, stride=6, mag_frac=0.30):
    """Return (code, mask) as flat uint8 arrays.

    code : 2 bits per (filter, sample) — phase quadrant.
    mask : 1 where the sample is reliable (response magnitude high enough).
    """
    if filters is None:
        filters = loggabor_bank(img_norm.shape)
    spectrum = np.fft.fft2(img_norm)
    bits, mags = [], []
    for filt in filters:
        resp = np.fft.ifft2(spectrum * filt)
        sub = resp[::stride, ::stride]
        bits.append(sub.real > 0)
        bits.append(sub.imag > 0)
        mags.append(np.abs(sub))
        mags.append(np.abs(sub))
    code = np.stack(bits).astype(np.uint8).reshape(-1)
    mag = np.stack(mags).reshape(-1)
    thr = mag_frac * float(np.median(mag))
    mask = (mag >= thr).astype(np.uint8)
    return code, mask


def code_length(size=IMG_SIZE, stride=6, nscale=4, norient=6):
    g = len(range(0, size, stride))
    return g * g * nscale * norient * 2

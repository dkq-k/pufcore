"""High-level PUF recognizer: enroll a template, verify a probe."""
from __future__ import annotations

import numpy as np

from .preprocess import IMG_SIZE, load_gray, normalize
from .features import gabor_code, loggabor_bank
from .register import align
from .matcher import fractional_hd


class Template:
    __slots__ = ("norm", "code", "mask", "meta")

    def __init__(self, norm, code, mask, meta=None):
        self.norm = norm
        self.code = code
        self.mask = mask
        self.meta = meta or {}

    def to_dict(self):
        return {
            "norm": self.norm,
            "code": np.packbits(self.code),
            "mask": np.packbits(self.mask),
            "n": len(self.code),
            "meta": self.meta,
        }

    @staticmethod
    def from_dict(d):
        n = int(d["n"])
        code = np.unpackbits(d["code"])[:n]
        mask = np.unpackbits(d["mask"])[:n]
        return Template(d["norm"], code, mask, dict(d.get("meta", {})))


class PUFRecognizer:
    """Enroll/verify optical PUFs with log-Gabor phase codes."""

    def __init__(self, size: int = IMG_SIZE):
        self.size = size
        self._filters = None

    def _bank(self):
        if self._filters is None:
            self._filters = loggabor_bank((self.size, self.size))
        return self._filters

    def _as_array(self, img):
        if isinstance(img, str):
            return load_gray(img, self.size)
        return np.asarray(img, dtype=np.float64)

    def enroll(self, img, meta=None) -> Template:
        norm = normalize(self._as_array(img), self.size)
        code, mask = gabor_code(norm, self._bank())
        return Template(norm, code, mask, meta)

    def verify(self, img, template: Template, threshold: float = 0.36):
        norm = normalize(self._as_array(img), self.size)
        aligned, shift = align(norm, template.norm)
        code, mask = gabor_code(aligned, self._bank())
        hd, n = fractional_hd(code, mask, template.code, template.mask)
        return {
            "hd": hd,
            "bits_compared": n,
            "genuine": bool(hd < threshold),
            "shift": shift,
            "threshold": threshold,
        }

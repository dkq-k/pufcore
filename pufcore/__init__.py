"""pufcore — optical Physical-Unclonable-Function recognition (MVP).

Log-Gabor phase coding + phase-correlation alignment + fractional Hamming
distance matching. Turns a photo of a physical random texture into a stable,
high-entropy binary code and verifies whether two photos are the same object.
"""
from .pipeline import PUFRecognizer, Template
from .matcher import fractional_hd, decide
from . import synth, evaluate, features, preprocess, register

__version__ = "0.1.0"
__all__ = [
    "PUFRecognizer", "Template", "fractional_hd", "decide",
    "synth", "evaluate", "features", "preprocess", "register",
]

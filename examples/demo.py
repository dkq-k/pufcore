"""End-to-end demo: enroll a PUF, verify a genuine re-capture and an impostor,
run the benchmark, and save visualizations to docs/ (PNG, PIL only).

    python examples/demo.py
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from PIL import Image, ImageDraw

from pufcore import PUFRecognizer, synth, evaluate

DOCS = os.path.join(os.path.dirname(__file__), "..", "docs")


def _to_img(arr):
    a = np.asarray(arr, dtype=np.float64)
    a = (a - a.min()) / (a.ptp() + 1e-9)
    return Image.fromarray((a * 255).astype(np.uint8), "L")


def save_panel(path):
    rec = PUFRecognizer()
    base = synth.make_puf(1000, 128)
    genuine = synth.capture(base, seed=7, shift=(3, -2), rot=1.5, blur=1.0,
                            noise=0.04, gamma=1.1, contrast=1.05)
    impostor = synth.make_puf(2000, 128)

    t = rec.enroll(base)
    g = rec.verify(genuine, t)
    im = rec.verify(impostor, t)

    grid = len(range(0, 128, 6))
    code_plane = t.code[: grid * grid].reshape(grid, grid)

    tiles = [
        (_to_img(base), "enrolled PUF"),
        (_to_img(genuine), f"genuine recapture\nHD {g['hd']:.3f} -> {'MATCH' if g['genuine'] else 'no'}"),
        (_to_img(impostor), f"different object\nHD {im['hd']:.3f} -> {'MATCH' if im['genuine'] else 'no match'}"),
        (_to_img(code_plane).resize((128, 128), Image.NEAREST), "phase code (1 plane)"),
    ]
    pad, tw, th = 14, 128, 128
    W = pad + len(tiles) * (tw + pad)
    H = pad + th + 42
    canvas = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(canvas)
    x = pad
    for img, label in tiles:
        canvas.paste(img.convert("RGB"), (x, pad))
        for i, line in enumerate(label.split("\n")):
            d.text((x, pad + th + 4 + i * 15), line, fill="black")
        x += tw + pad
    canvas.save(path)


def save_histogram(path, r):
    g, im = r["_genuine"], r["_impostor"]
    W, H, pad = 640, 320, 40
    canvas = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(canvas)
    bins = np.linspace(0, 0.6, 61)
    gh, _ = np.histogram(g, bins=bins)
    ih, _ = np.histogram(im, bins=bins)
    top = max(gh.max(), ih.max()) or 1
    bw = (W - 2 * pad) / (len(bins) - 1)
    base_y = H - pad
    for i in range(len(bins) - 1):
        x = pad + i * bw
        for hist, color in ((ih, (224, 70, 63)), (gh, (15, 162, 92))):
            h = (hist[i] / top) * (H - 2 * pad)
            if h > 0:
                d.rectangle([x, base_y - h, x + bw - 1, base_y], fill=color)
    d.line([pad, base_y, W - pad, base_y], fill="black")
    d.text((pad, 8), "PUF Hamming-distance distributions", fill="black")
    d.text((pad, 22), f"green=genuine  red=impostor   d'={r['decidability']:.2f}  EER={r['eer']*100:.2f}%",
           fill="black")
    for frac, lbl in ((0, "0.0"), (0.5, "0.3"), (1.0, "0.6")):
        x = pad + frac * (W - 2 * pad)
        d.text((x - 6, base_y + 6), lbl, fill="black")
    canvas.save(path)


def main():
    os.makedirs(DOCS, exist_ok=True)
    print("running benchmark ...")
    r = evaluate.run(n_objects=40, n_probes=6, seed=0)
    print("\n" + evaluate.format_report(r))
    save_panel(os.path.join(DOCS, "panel.png"))
    save_histogram(os.path.join(DOCS, "benchmark.png"), r)
    print("saved docs/panel.png and docs/benchmark.png")


if __name__ == "__main__":
    main()

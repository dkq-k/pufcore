# pufcore

**Optical Physical-Unclonable-Function (PUF) recognition — a real algorithm MVP.**

물리적 복제방지 패턴(PUF)을 사진 한 장으로 인식·대조하는 **실제 알고리즘** MVP.
반도체·홀로그램·랜덤 섬유/스페클 같은 *복제 불가능한 물리 구조*를 촬영해, 조명·흔들림·노이즈가
있어도 **같은 물체인지** 판별합니다. (종량제봉투·명품·의약품 정품인증 등에 사용되는 광학 PUF 원리)

It turns a photo of a physical random texture into a stable, high-entropy binary
code and decides whether two photos are the **same physical object** — the core
of optical anti-counterfeiting. No cloud, no external services, ~200 lines of
NumPy.

![benchmark](docs/benchmark.png)

Genuine re-captures (green) and different objects (red) are **completely
separated**: decidability `d' = 7.95`, Equal Error Rate `0.00%` on the synthetic
benchmark.

![panel](docs/panel.png)

## How it works

The pipeline is the same phase-coding approach that powers iris recognition
(Daugman), applied to arbitrary physical textures:

```
 photo ─► preprocess ─► align ─► log-Gabor phase code ─► fractional Hamming ─► decision
          (high-pass,    (phase   (2 bits / sample:        (over reliable        genuine if
           z-score)       corr.)   sign of Re & Im)         bits only)           HD < τ)
```

1. **Preprocess** (`preprocess.py`) — grayscale, resize, high-pass to remove the
   illumination gradient, z-score. The code then depends on *texture*, not lighting.
2. **Align** (`register.py`) — phase correlation recovers the pixel shift of a
   hand-held re-photograph so probe and template line up.
3. **Feature code** (`features.py`) — a bank of complex **log-Gabor** filters
   (scales × orientations). At each sample the *phase quadrant* of the response is
   quantized to 2 bits. Phase is stable to contrast/lighting yet unique to the
   micro-structure. A reliability **mask** drops low-magnitude samples.
4. **Match** (`matcher.py`) — fractional **Hamming distance** over the jointly
   reliable bits. ~0 for the same object, ~0.5 for independent objects.

Why this is unclonable-friendly: two *different* physical objects produce codes
that differ in ~50% of bits (like flipping coins), while noisy re-captures of the
*same* object stay well under the threshold. A counterfeiter who photocopies the
printed code cannot reproduce the physical micro-texture, so its code won't match.

## Install

```bash
pip install -r requirements.txt      # numpy, pillow
```

## Quickstart

Run the benchmark (genuine vs impostor separation, d′, EER, FAR/FRR):

```bash
python -m pufcore eval --objects 40 --probes 6
```

Enroll a real image and verify another photo of it:

```bash
python -m pufcore enroll  object_photo.png  template.npz
python -m pufcore verify  object_photo_2.png template.npz
#  Hamming distance : 0.1472  (20246 bits)
#  decision         : GENUINE   (threshold 0.36)
```

Python API:

```python
from pufcore import PUFRecognizer, synth

rec  = PUFRecognizer()
base = synth.make_puf(seed=42)                 # or your camera image (H×W float/greyscale)
tmpl = rec.enroll(base)

probe = synth.capture(base, shift=(3, -2), rot=1.5, blur=1.0, noise=0.04)  # simulated re-photo
print(rec.verify(probe, tmpl))
# {'hd': 0.15, 'genuine': True, 'bits_compared': 20431, 'shift': (-3, 2), 'threshold': 0.36}
```

Regenerate the figures above:

```bash
python examples/demo.py     # writes docs/panel.png, docs/benchmark.png
```

## Benchmark

```
genuine  HD : 0.160 ± 0.059   (max 0.275)     # same object, noisy re-capture
impostor HD : 0.500 ± 0.013   (min 0.463)     # different objects
decidability: 7.95            EER : 0.000%
```

Synthetic PUFs are cleaner than real captures, so real-world `d'` will be lower;
the algorithm, coding and matching are exactly what a physical deployment uses —
you feed real camera crops into the same `enroll` / `verify`.

## Scope

MVP: single-crop verification with translation alignment and a synthetic capture
model for benchmarking. Natural next steps: ROI/rotation registration, a fuzzy
extractor (helper data + error-correcting code) to derive a *repeatable
cryptographic key* from the code, and evaluation on real camera datasets.

## Layout

```
pufcore/preprocess.py   illumination-normalize
pufcore/features.py     log-Gabor phase coding  (the core)
pufcore/register.py     phase-correlation alignment
pufcore/matcher.py      fractional Hamming distance
pufcore/synth.py        synthetic PUF + capture simulator
pufcore/pipeline.py     PUFRecognizer (enroll / verify)
pufcore/evaluate.py     genuine/impostor benchmark (d', EER, FAR/FRR)
examples/demo.py        end-to-end demo + figures
tests/test_pufcore.py   tests
```

## License

MIT — see [LICENSE](LICENSE).

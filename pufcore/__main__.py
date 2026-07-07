"""Command-line interface: enroll / verify / eval.

    python -m pufcore eval
    python -m pufcore enroll  bag_photo.png  template.npz
    python -m pufcore verify  bag_photo2.png template.npz
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from .pipeline import PUFRecognizer, Template


def _save_template(t: Template, path: str):
    d = t.to_dict()
    np.savez_compressed(path, norm=d["norm"], code=d["code"], mask=d["mask"],
                        n=d["n"], meta=json.dumps(d["meta"]))


def _load_template(path: str) -> Template:
    z = np.load(path, allow_pickle=False)
    return Template.from_dict({
        "norm": z["norm"], "code": z["code"], "mask": z["mask"],
        "n": int(z["n"]), "meta": json.loads(str(z["meta"])),
    })


def cmd_enroll(args):
    rec = PUFRecognizer()
    t = rec.enroll(args.image, meta={"source": args.image})
    _save_template(t, args.template)
    print(f"enrolled {args.image} -> {args.template}  ({len(t.code)} bits)")


def cmd_verify(args):
    rec = PUFRecognizer()
    t = _load_template(args.template)
    res = rec.verify(args.image, t, threshold=args.threshold)
    print(f"Hamming distance : {res['hd']:.4f}  ({res['bits_compared']} bits)")
    print(f"decision         : {'GENUINE ✓' if res['genuine'] else 'COUNTERFEIT ✗'}"
          f"  (threshold {res['threshold']:.2f})")
    return 0 if res["genuine"] else 2


def cmd_eval(args):
    from . import evaluate
    r = evaluate.run(n_objects=args.objects, n_probes=args.probes,
                     seed=args.seed, threshold=args.threshold, verbose=True)
    print("\n" + evaluate.format_report(r))


def main(argv=None):
    p = argparse.ArgumentParser(prog="pufcore", description="Optical PUF recognition")
    sub = p.add_subparsers(dest="cmd", required=True)

    pe = sub.add_parser("enroll", help="enroll a PUF image into a template file")
    pe.add_argument("image")
    pe.add_argument("template")
    pe.set_defaults(func=cmd_enroll)

    pv = sub.add_parser("verify", help="verify a probe image against a template")
    pv.add_argument("image")
    pv.add_argument("template")
    pv.add_argument("--threshold", type=float, default=0.36)
    pv.set_defaults(func=cmd_verify)

    pev = sub.add_parser("eval", help="run the genuine/impostor benchmark")
    pev.add_argument("--objects", type=int, default=40)
    pev.add_argument("--probes", type=int, default=6)
    pev.add_argument("--seed", type=int, default=0)
    pev.add_argument("--threshold", type=float, default=0.36)
    pev.set_defaults(func=cmd_eval)

    args = p.parse_args(argv)
    return args.func(args) or 0


if __name__ == "__main__":
    sys.exit(main())

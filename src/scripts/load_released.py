"""Embed a downstream cohort with a released checkpoint.

    python load_released.py --model glucoprism --seed 0 --cohort stanford --readout zTzS

GlucoPRISM readouts: zTzS (filtered, the deployed readout), full, zT, zS, zA,
raw_zTzS and raw_full. The other released models have one readout, native.
Pass --save to write the array to GLUCOPRISM_OUT/embeddings/.
"""
from __future__ import annotations

import os as _os, sys as _sys
from pathlib import Path as _P
ROOT = _P(_os.environ.get("GLUCOPRISM_ROOT", _P(__file__).resolve().parents[2]))
OUTDIR = _P(_os.environ.get("GLUCOPRISM_OUT", ROOT / "artifacts"))
for _p in (ROOT / "src" / "core", ROOT / "baselines", ROOT / "src" / "core" / "released_model"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import argparse

import numpy as np

from cgmkit import encoders


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default="glucoprism",
                    choices=["glucoprism", "glucofm", "cgm_jepa", "x_cgm_jepa", "gluformer"])
    ap.add_argument("--cohort", default="stanford", choices=["cgmacros", "stanford", "hall", "shanghait2dm"])
    ap.add_argument("--seed", type=int, default=None, help="released seed (default: the model's default)")
    ap.add_argument("--readout", default=None, help="default: zTzS for GlucoPRISM, native otherwise")
    ap.add_argument("--save", action="store_true")
    a = ap.parse_args()
    readout = a.readout or ("zTzS" if a.model == "glucoprism" else "native")
    x = encoders.embed_cohort(a.model, a.cohort, seed=a.seed)[readout]
    print(f"{a.model} {a.cohort} {readout}: {x.shape[0]} windows x {x.shape[1]} dimensions")
    if a.save:
        from cgmkit import release_weights
        seed = release_weights.default_seed(a.model) if a.seed is None else a.seed
        out = OUTDIR / "embeddings" / f"{a.model}-s{seed}__{a.cohort}__{readout}.npy"
        out.parent.mkdir(parents=True, exist_ok=True)
        np.save(out, x)
        print(f"wrote {out}")


if __name__ == "__main__":
    main()

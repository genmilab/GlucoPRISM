"""Step 2 of the CGMacros postprandial-response evaluation: frozen embeddings.

Embeds every meal window with each released encoder; GlucoPRISM uses the
filtered readout. The densified 288-point window is stored as a raw control.

    python src/evaluations/ppgr_cgmacros/embed.py
"""
from __future__ import annotations

import os as _os, sys as _sys
from pathlib import Path as _P
ROOT = _P(_os.environ.get("GLUCOPRISM_ROOT", _P(__file__).resolve().parents[3]))
OUTDIR = _P(_os.environ.get("GLUCOPRISM_OUT", ROOT / "artifacts"))
for _p in (ROOT / "src" / "core", ROOT / "baselines", ROOT / "src" / "core" / "released_model"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import argparse

import numpy as np

from cgmkit import encoders
from cgmkit.data.windows import densify

MODELS = ["gluformer", "cgm_jepa", "x_cgm_jepa", "glucofm", "glucoprism"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--models", nargs="+", default=MODELS, choices=encoders.MODELS)
    ap.add_argument("--out", type=_P, default=OUTDIR / "ppgr")
    a = ap.parse_args()
    d = np.load(a.out / "ppgr_windows.npz", allow_pickle=True)
    emb = {}
    for model in a.models:
        readout = "zTzS" if model == "glucoprism" else "native"
        emb[model] = encoders.embed(model, d["glucose"], d["mask"], d["start_idx"])[readout]
        print(f"{model}: {emb[model].shape}", flush=True)
    emb["raw_window"] = np.stack([densify(g, m) for g, m in zip(np.nan_to_num(d["glucose"]), d["mask"])])
    np.savez_compressed(a.out / "ppgr_embeddings.npz", **emb)
    print(f"wrote {a.out / 'ppgr_embeddings.npz'}")


if __name__ == "__main__":
    main()

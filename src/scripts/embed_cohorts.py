"""Embed the four downstream cohorts, one file per readout.

    python embed_cohorts.py --released                          # released GlucoPRISM (seed 5)
    python embed_cohorts.py --released --seeds 0 1 2            # the seeds averaged in the tables
    python embed_cohorts.py --released --models glucofm cgm_jepa x_cgm_jepa gluformer --seeds 0 1 2
    python embed_cohorts.py                                     # every GlucoPRISM run under GLUCOPRISM_RUNS
    python embed_cohorts.py --match noprotocol                  # runs whose name contains a substring

Writes `GLUCOPRISM_OUT/embeddings/<run>__<cohort>__<readout>.npy`. Released
weights are named `<model>-s<seed>`. GlucoPRISM readouts are full, zTzS
(filtered), zT, zS, zA, raw_full and raw_zTzS; the baselines have `native`.
"""
from __future__ import annotations

import os as _os, sys as _sys
from pathlib import Path as _P
ROOT = _P(_os.environ.get("GLUCOPRISM_ROOT", _P(__file__).resolve().parents[2]))
OUTDIR = _P(_os.environ.get("GLUCOPRISM_OUT", ROOT / "artifacts"))
RUNS = _P(_os.environ.get("GLUCOPRISM_RUNS", OUTDIR / "runs"))
for _p in (ROOT / "src" / "core", ROOT / "baselines", ROOT / "src" / "core" / "released_model"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import argparse

import numpy as np

from cgmkit import encoders

COHORTS = ["cgmacros", "stanford", "hall", "shanghait2dm"]
OUT = OUTDIR / "embeddings"


def glucoprism_runs(match: str | None):
    """(run name, checkpoint) for every GlucoPRISM training run."""
    if not RUNS.exists():
        return []
    found = []
    for folder in sorted(p for p in RUNS.iterdir() if p.is_dir()):
        if match and match not in folder.name:
            continue
        for ck in (folder / "checkpoints" / "glucoprism.pt", folder / "checkpoint.pt"):
            if ck.exists():
                if ck.name == "checkpoint.pt":
                    import torch
                    if torch.load(ck, map_location="cpu", weights_only=False).get("model") != "glucoprism":
                        continue
                found.append((folder.name, ck))
                break
    return found


def main():
    from cgmkit import release_weights
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--released", action="store_true", help="embed released weights")
    ap.add_argument("--models", nargs="+", default=["glucoprism"],
                    choices=["glucoprism", "glucofm", "cgm_jepa", "x_cgm_jepa", "gluformer"],
                    help="released models to embed (with --released)")
    ap.add_argument("--seeds", type=int, nargs="+", default=None,
                    help="released seeds (default: each model's default seed)")
    ap.add_argument("--match", default=None, help="only runs whose name contains this substring")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.released:
        jobs = [(model, f"{model}-s{seed}", None, seed) for model in a.models
                for seed in (a.seeds or [release_weights.default_seed(model)])]
    else:
        jobs = [("glucoprism", run, ck, None) for run, ck in glucoprism_runs(a.match)]
    if not jobs:
        raise SystemExit(f"no GlucoPRISM runs under {RUNS}; pass --released to embed the shipped weights")
    for model, run, ck, seed in jobs:
        for cohort in COHORTS:
            readouts = encoders.embed_cohort(model, cohort, checkpoint=ck, seed=seed)
            for readout, arr in readouts.items():
                np.save(OUT / f"{run}__{cohort}__{readout}.npy", arr)
        print(f"embedded {run}", flush=True)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()

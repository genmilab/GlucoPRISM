"""Within-cohort benchmark on the frozen folds for every embedded run.

Scores every run embedded by `embed_cohorts.py` on the 14 task-cohort cells at
window and subject level (5 subject-grouped folds x 10 repeats from
`data/processed/splits_frozen.json`), for each requested readout. Results are
appended to `glucoprism_scores.csv` after every (run, readout), so the job can
be interrupted and resumed.

    python probe_frozen_folds.py --blocks full zTzS
"""
from __future__ import annotations

import os as _os, sys as _sys
from pathlib import Path as _P
ROOT = _P(_os.environ.get("GLUCOPRISM_ROOT", _P(__file__).resolve().parents[2]))
OUTDIR = _P(_os.environ.get("GLUCOPRISM_OUT", ROOT / "artifacts"))
for _p in (ROOT / "src" / "core", ROOT / "src" / "core" / "released_model"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import argparse
import warnings

import numpy as np
import pandas as pd

from cgmkit import encoders
from cgmkit.eval.benchmark import COHORTS, within_cohort

warnings.filterwarnings("ignore")
EMB = OUTDIR / "embeddings"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--blocks", nargs="*", default=["full", "zTzS", "zT", "native"],
                    help="readouts to score; missing ones are skipped")
    ap.add_argument("--runs", nargs="*", default=None, help="restrict to these runs")
    ap.add_argument("--out", type=_P, default=OUTDIR / "glucoprism_scores.csv")
    a = ap.parse_args()

    runs = sorted({p.name.split("__")[0] for p in EMB.glob("*__cgmacros__*.npy")})
    if a.runs:
        runs = [r for r in runs if r in set(a.runs)]
    done = set()
    if a.out.exists():
        done = set(map(tuple, pd.read_csv(a.out)[["run", "block"]].drop_duplicates().to_numpy()))
    subjects = {c: encoders.load_cohort(c)["subject"].astype(str) for c in COHORTS}
    print(f"{'run':<28}{'block':<9}{'window PR/ROC':>16}{'subject PR/ROC':>17}", flush=True)
    for run in runs:
        for block in a.blocks:
            if (run, block) in done:
                continue
            try:
                emb = {c: np.load(EMB / f"{run}__{c}__{block}.npy") for c in COHORTS}
            except FileNotFoundError:
                continue
            rows = pd.DataFrame(within_cohort(emb, subjects)).assign(run=run, block=block)
            rows.to_csv(a.out, mode="a", header=not a.out.exists(), index=False)
            w = rows[rows.level == "window"][["pr", "auc"]].mean()
            s = rows[rows.level == "subject"][["pr", "auc"]].mean()
            print(f"{run:<28}{block:<9}{w.pr:>7.1f} /{w.auc:>6.1f}{s.pr:>10.1f} /{s.auc:>6.1f}", flush=True)
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()

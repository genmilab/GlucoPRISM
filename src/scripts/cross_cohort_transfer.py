"""Cross-cohort transfer over twelve directions (Tables 4, 18 and 19).

Following Li et al. (2026): no cross-validation; a frozen-encoder logistic
probe is fitted on every labelled window of the source cohort and scored on
every labelled window of the target cohort, for diabetes risk and insulin
resistance among CGMacros, Stanford and Hall. Target labels are used for
scoring only. See `cgmkit.eval.transfer` for the exact protocol.

Encoders can come from four places:

  --released            the shipped weights: GlucoPRISM (filtered and full
                        readouts), GlucoFM, CGM-JEPA, X-CGM-JEPA, GluFormer-tiny;
                        --seeds picks released seeds (default: each model's default)
  --runs RUN[:READOUT]  trained checkpoints under GLUCOPRISM_RUNS/RUN
  --npy TAG:READOUT     embeddings written by embed_cohorts.py
  --baselines NAME      zero-shot embeddings written by embed_zeroshot.py

Rows are merged into `transfer_directions.csv` (one line per run and
direction). Runs named `<arm>-s<seed>` are summarised as mean and SD over seeds.

    python cross_cohort_transfer.py --released --seeds 0 1 2
    python transfer_by_target_group.py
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
import pandas as pd

from cgmkit import encoders
from cgmkit.eval.transfer import COHORTS, cohort_subjects, transfer

RELEASED = [("glucoprism", ("zTzS", "full")), ("glucofm", ("native",)), ("cgm_jepa", ("native",)),
            ("x_cgm_jepa", ("native",)), ("gluformer", ("native",))]


def run_checkpoint(run: str):
    """(model, checkpoint path) for a trained run directory."""
    folder = RUNS / run
    for name, model in (("checkpoint.pt", None), ("checkpoints/glucoprism.pt", "glucoprism"),
                        ("checkpoints/glucofm.pt", "glucofm")):
        path = folder / name
        if path.exists():
            if model is None:
                import torch
                model = torch.load(path, map_location="cpu", weights_only=False)["model"]
            return model, path
    raise FileNotFoundError(f"no checkpoint under {folder}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--released", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="+", default=None, help="released seeds")
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--npy", nargs="*", default=[])
    ap.add_argument("--baselines", nargs="*", default=[])
    ap.add_argument("--out", type=_P, default=OUTDIR / "transfer_directions.csv")
    a = ap.parse_args()

    subjects = cohort_subjects()
    jobs = []
    if a.released:
        from cgmkit import release_weights
        for model, readouts in RELEASED:
            for seed in a.seeds or [release_weights.default_seed(model)]:
                emb = {c: encoders.embed_cohort(model, c, seed=seed) for c in COHORTS}
                for readout in readouts:
                    jobs.append((f"{model}-s{seed}:{readout}", {c: emb[c][readout] for c in COHORTS}))
    for spec in a.runs:
        run, _, readout = spec.partition(":")
        model, path = run_checkpoint(run)
        readout = readout or ("zTzS" if model == "glucoprism" else "native")
        jobs.append((f"{run}:{readout}", {c: encoders.embed_cohort(model, c, checkpoint=path)[readout]
                                          for c in COHORTS}))
    for spec in a.npy:
        tag, _, readout = spec.partition(":")
        readout = readout or "full"
        jobs.append((f"{tag}:{readout}",
                     {c: np.load(OUTDIR / "embeddings" / f"{tag}__{c}__{readout}.npy") for c in COHORTS}))
    for name in a.baselines:
        jobs.append((name, {c: np.load(OUTDIR / "baseline_emb" / f"{name}__{c}.npy") for c in COHORTS}))
    if not jobs:
        ap.error("nothing to evaluate; pass --released, --runs, --npy or --baselines")

    rows = pd.DataFrame([dict(r, run=run) for run, emb in jobs for r in transfer(emb, subjects)])
    rows = rows[rows.subset == "all"].drop(columns="subset")
    if a.out.exists():
        old = pd.read_csv(a.out)
        rows = pd.concat([old[~old.run.isin(rows.run.unique())], rows], ignore_index=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    rows.to_csv(a.out, index=False)

    rows["arm"] = rows.run.str.replace(r"-s\d+(?=:|$)", "", regex=True)
    per_seed = rows.groupby(["arm", "run", "src", "tgt", "task"])[["auc", "pr"]].mean()
    table = per_seed.groupby(["arm", "src", "tgt", "task"]).agg(["mean", "std"]).round(1)
    print(table.to_string())
    average = rows.groupby(["arm", "run"])[["auc", "pr", "ece", "brier"]].mean().groupby("arm").agg(["mean", "std"])
    print("\nAverage over the twelve directions\n" + average.round(3).to_string())
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()

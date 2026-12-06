"""Within-cohort benchmark table: every model, one probe, one set of frozen folds.

Collects the 14-cell window- and subject-level scores written by
`probe_frozen_folds.py` (GlucoPRISM runs) and `baselines/common/probe_zeroshot.py` (zero-shot
baselines), averages over the 14 cells within each run, and reports mean and
SD over seeds for runs named `<arm>-s<seed>`.

    python build_results_table.py
"""
from __future__ import annotations

import os as _os
from pathlib import Path as _P
ROOT = _P(_os.environ.get("GLUCOPRISM_ROOT", _P(__file__).resolve().parents[2]))
OUTDIR = _P(_os.environ.get("GLUCOPRISM_OUT", ROOT / "artifacts"))

import pandas as pd

SOURCES = ("glucoprism_scores.csv", "pretrained_scores.csv", "baseline_scores.csv")


def main():
    frames = []
    for name in SOURCES:
        path = OUTDIR / name
        if path.exists():
            d = pd.read_csv(path)
            if "block" in d.columns:
                d["run"] = d.run + ":" + d.block
            frames.append(d[["run", "level", "cohort", "task", "pr", "auc", "f1"]])
    if not frames:
        raise SystemExit(f"no score files in {OUTDIR}; run the probing scripts first")
    df = pd.concat(frames, ignore_index=True)
    df["arm"] = df.run.str.replace(r"-s\d+(?=:|$)", "", regex=True)
    per_run = df.groupby(["level", "arm", "run"])[["pr", "auc", "f1"]].mean()
    table = per_run.groupby(["level", "arm"]).agg(["mean", "std"])
    table["seeds"] = per_run.groupby(["level", "arm"]).size()
    for level in ("window", "subject"):
        part = table.loc[level].sort_values(("auc", "mean"), ascending=False)
        print(f"\n{level} level, mean over 14 task-cohort cells (percent)\n" + part.round(2).to_string())
    table.to_csv(OUTDIR / "results_table.csv")
    df.to_csv(OUTDIR / "results_cells.csv", index=False)
    print(f"\nwrote {OUTDIR / 'results_table.csv'}")


if __name__ == "__main__":
    main()

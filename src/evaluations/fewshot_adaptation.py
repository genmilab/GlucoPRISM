"""Few-shot adaptation with frozen encoders (Figure 6), following Li et al. (2026).

For each of the 14 task-cohort cells: 5 stratified subject folds x 10 repeats x
5 support draws per budget. Budgets are 1-5 labelled support subjects per
class, and 1-50% of each training subject's windows. The probe is fitted on
the support windows and scored on every held-out window. Scores are averaged
over folds, draws and repeats, then over the 14 cells.

    python src/evaluations/fewshot_adaptation.py --workers 4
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
from multiprocessing import get_context

import numpy as np
import pandas as pd

from cgmkit import encoders
from cgmkit.data.labels import TASK_MATRIX
from cgmkit.eval import fewshot as F

MODELS = ["cgm_jepa", "x_cgm_jepa", "gluformer", "cgmformer", "glucofm", "glucoprism"]


def score_cell(job):
    model, readout, cohort, task, x, subjects = job
    ids, groups, y = F.labelled(cohort, task, subjects)
    x, classes = x[ids], np.unique(y)
    rows = []
    for regime, budget in F.BUDGETS:
        for split in F.stratified_folds(groups, y):
            for draw in range(F.DRAWS):
                tr, te = F.support(cohort, task, groups, y, classes, split, regime, budget, draw)
                p = F.fit_predict(x[tr], y[tr], x[te], classes)
                rows.append({"model": model, "readout": readout, "cohort": cohort, "task": task,
                             "regime": regime, "budget": budget, "repeat": split["repeat"],
                             "fold": split["fold"], "draw": draw, **F.metrics(y[te], p, classes)})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    ap.add_argument("--readout", default="zTzS", help="GlucoPRISM readout (default: filtered)")
    ap.add_argument("--checkpoint", default=None, help="GlucoPRISM training checkpoint instead of the release")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", type=_P, default=OUTDIR / "fewshot")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    jobs = []
    for model in a.models:
        readout = a.readout if model == "glucoprism" else "native"
        for cohort, tasks in TASK_MATRIX.items():
            data = encoders.load_cohort(cohort)
            x = encoders.embed(model, data["glucose"], data["mask"], data["start_idx"],
                               checkpoint=a.checkpoint if model == "glucoprism" else None)[readout]
            jobs += [(model, readout, cohort, task, x, data["subject"].astype(str)) for task in tasks]
        print(f"embedded {model}", flush=True)

    if a.workers > 1:
        with get_context("spawn").Pool(a.workers) as pool:
            parts = pool.map(score_cell, jobs, chunksize=1)
    else:
        parts = [score_cell(j) for j in jobs]
    folds = pd.DataFrame([r for part in parts for r in part])
    folds.to_csv(a.out / "fewshot_fold_scores.csv.gz", index=False)
    avg, cell = F.summarise(folds, ["model", "readout", "regime", "budget"])
    cell.to_csv(a.out / "fewshot_per_task.csv", index=False)
    avg.to_csv(a.out / "fewshot_task_averaged.csv", index=False)
    print(avg.pivot_table(index=["regime", "budget"], columns="model", values="pr_auc").round(2).to_string())
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()

"""Paired Wilcoxon signed-rank tests across the 14 cells, with Holm correction.

Every model is scored on the same 14 task-cohort cells and the same frozen
folds, so the paired unit is the cell (averaged over seeds). The reference is
the retrained GlucoFM; the Holm correction runs over the confirmatory family,
GlucoPRISM's filtered readout and the baselines, declared before results are
read (`--expect-k`). Cliff's delta is reported as the effect size.

    python build_results_table.py
    python significance_within_cohort.py --level window --metric auc
"""
from __future__ import annotations

import os as _os, sys as _sys
from pathlib import Path as _P
ROOT = _P(_os.environ.get("GLUCOPRISM_ROOT",
                          _P(__file__).resolve().parents[2]))
OUTDIR = _P(_os.environ.get("GLUCOPRISM_OUT", ROOT / "artifacts"))
RUNS = _P(_os.environ.get("GLUCOPRISM_RUNS", OUTDIR / "runs"))
EXTERNAL = _P(_os.environ.get("GLUCOPRISM_EXTERNAL", ROOT / "external"))
REFERENCE = ROOT / "src" / "core" / "released_model"
for _p in (ROOT / "src" / "core", ROOT / "baselines", ROOT / "src" / "scripts",
           REFERENCE,
           _P(__file__).resolve().parent):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))


import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

A = (OUTDIR)


def cliffs_delta(x, y):
    """Non-parametric effect size: P(x>y) - P(x<y), in [-1, 1].

    Reported instead of Cohen's d because 14 paired cells are not normal and a
    standardised mean difference would overstate precision.
    """
    x, y = np.asarray(x), np.asarray(y)
    gt = sum((xi > yj) for xi in x for yj in y)
    lt = sum((xi < yj) for xi in x for yj in y)
    return (gt - lt) / (len(x) * len(y))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="glucofm")
    ap.add_argument("--metric", default="auc", choices=["auc", "pr", "f1"])
    ap.add_argument("--level", default="window", choices=["window", "subject"])
    ap.add_argument("--expect-k", type=int, default=None,
                    help="size of the pre-declared confirmatory family; the "
                         "run fails if the family that materialises differs. "
                         "The paper declares k=11.")
    ap.add_argument("--family", default="confirmatory",
                    choices=["confirmatory", "all"],
                    help="'confirmatory': GlucoPRISM's filtered readout and the "
                         "baselines; 'all': every scored configuration")
    ap.add_argument("--released", nargs="*", default=["glucoprism:zTzS"])
    a = ap.parse_args()

    df = pd.read_csv(A / "results_cells.csv")
    d = df[df.level == a.level]
    # One value per (model, cell): average over seeds first, so the paired unit
    # is the cell, not the seed-cell.
    piv = d.groupby(["arm", "cohort", "task"])[a.metric].mean().unstack(["cohort", "task"])
    if a.ref not in piv.index:
        raise SystemExit(f"reference {a.ref!r} not present")
    ref = piv.loc[a.ref]

    # Ablations of GlucoPRISM explore one model and are reported uncorrected;
    # the confirmatory family is its filtered readout plus the baselines.
    if a.family == "confirmatory":
        keep = set(a.released) | {m for m in piv.index
                                  if not m.startswith("glucoprism") and m != a.ref}
        piv = piv.loc[[m for m in piv.index if m in keep or m == a.ref]]

    rows = []
    for m in piv.index:
        if m == a.ref:
            continue
        v = piv.loc[m]
        both = v.notna() & ref.notna()
        x, y = v[both].to_numpy(float), ref[both].to_numpy(float)
        diff = x - y
        try:
            stat, p = wilcoxon(x, y)
        except ValueError:
            p = 1.0
        rows.append(dict(model=m, n=int(both.sum()), mean_delta=diff.mean(),
                         median_delta=float(np.median(diff)),
                         wins=int((diff > 0).sum()), p_raw=p,
                         cliffs=cliffs_delta(x, y)))

    r = pd.DataFrame(rows).sort_values("p_raw").reset_index(drop=True)
    # Holm-Bonferroni: sort p ascending, threshold alpha/(m-i), and once a test
    # fails every later one fails too.
    #
    # The family size is DERIVED from whichever models happen to be in
    # results_cells.csv. That is a silent-drift hazard: a multiplicity
    # correction is only meaningful against a family declared before results are
    # read, and if a baseline is missing upstream the correction quietly gets
    # weaker. --expect-k makes the declared size explicit and fails loudly.
    m = len(r)
    if a.expect_k and m != a.expect_k:
        raise SystemExit(
            f"confirmatory family has {m} members but --expect-k={a.expect_k} "
            f"was declared.\nPresent: {sorted(r.model)}\n"
            f"A missing baseline weakens the correction; add it upstream "
            f"rather than accepting the smaller family.")
    r["p_holm"] = [min(1.0, (m - i) * p) for i, p in enumerate(r.p_raw)]
    r["p_holm"] = np.maximum.accumulate(r.p_holm)
    r["sig"] = np.where(r.p_holm < 0.05, "*", "")

    print(f"\nPaired Wilcoxon over {int(r.n.max())} cells vs {a.ref!r} "
          f"({a.level} level, {a.metric.upper()})")
    print(f"Family: {a.family} (k = {m}). Holm-Bonferroni; * = adjusted p < .05\n")
    print(f"{'model':<48}{'mean d':>8}{'wins':>6}{'p raw':>9}{'p holm':>9}"
          f"{'cliff':>7}  ")
    print("-" * 90)
    for _, x in r.iterrows():
        print(f"{x.model:<48}{x.mean_delta:>+8.2f}{x.wins:>4}/{x.n:<2}"
              f"{x.p_raw:>9.4f}{x.p_holm:>9.4f}{x.cliffs:>+7.2f}  {x.sig}")

    r.to_csv(A / f"significance_{a.level}_{a.metric}.csv", index=False)
    print(f"\nwrote significance_{a.level}_{a.metric}.csv")
    print("\nCliff's delta: |d|<0.15 negligible, <0.33 small, <0.47 medium, "
          "else large.")


if __name__ == "__main__":
    main()

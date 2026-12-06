"""Transfer by target group (Tables 8 and 9).

Reads `transfer_directions.csv` (from cross_cohort_transfer.py) and compares
three arms paired by seed and direction: the filtered readout, the full
readout of the same encoder, and GlucoFM. Groups are the 8 directions not into
CGMacros, the 4 into CGMacros (the cohort recorded with two sensor types), all
12, and every leave-one-target-cohort-out subset. Intervals resample seeds and
directions jointly (10,000 replicates).

    python cross_cohort_transfer.py --runs glucoprism-s0:zTzS glucoprism-s0:full glucofm-s0 ...
    python transfer_by_target_group.py
"""
from __future__ import annotations

import os as _os, sys as _sys
from pathlib import Path as _P
ROOT = _P(_os.environ.get("GLUCOPRISM_ROOT", _P(__file__).resolve().parents[2]))
OUTDIR = _P(_os.environ.get("GLUCOPRISM_OUT", ROOT / "artifacts"))
for _p in (ROOT / "src" / "core",):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import argparse

import pandas as pd

from cgmkit.eval.bootstrap import paired_differences, target_groups


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rows", type=_P, default=OUTDIR / "transfer_directions.csv")
    ap.add_argument("--filtered", default="glucoprism:zTzS")
    ap.add_argument("--full", default="glucoprism:full")
    ap.add_argument("--baseline", default="glucofm:native")
    ap.add_argument("--out", type=_P, default=OUTDIR / "transfer_by_target_group.csv")
    a = ap.parse_args()

    df = pd.read_csv(a.rows)
    df["method"] = df.run.str.replace(r"-s\d+(?=:|$)", "", regex=True)
    df["seed"] = df.run.str.extract(r"-s(\d+)(?::|$)", expand=False).astype(float)
    df = df[df.method.isin([a.filtered, a.full, a.baseline])]
    if df.seed.isna().any():
        raise SystemExit("every run must be named <arm>-s<seed>")
    seeds = set.intersection(*(set(df[df.method == m].seed) for m in (a.filtered, a.full, a.baseline)))
    df = df[df.seed.isin(seeds)]

    means = []
    for name, select in target_groups().items():
        part = select(df)
        means.append(part.groupby("method").auc.mean().rename(name))
    print("Mean ROC-AUC by direction group\n" + pd.concat(means, axis=1).round(2).T.to_string())

    table = pd.concat([paired_differences(df, a.full, [a.filtered], metrics=("auc",)),
                       paired_differences(df, a.baseline, [a.full, a.filtered], metrics=("auc",))],
                      ignore_index=True)
    table.to_csv(a.out, index=False)
    table["contrast"] = table.method + " - " + table.reference
    print("\nPaired differences (ROC-AUC points, 95% interval over seeds and directions)")
    print(table[["contrast", "group", "d_auc", "d_auc_lo", "d_auc_hi", "wins", "n_directions"]]
          .round(2).to_string(index=False))
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()

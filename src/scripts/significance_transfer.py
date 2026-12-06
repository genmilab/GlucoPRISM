"""Paired Wilcoxon signed-rank tests with Holm correction on cross-cohort transfer.

The paired unit is one (source, target, task) direction, averaged over seeds
within each arm; the reference is the retrained GlucoFM. The Holm correction
runs over the confirmatory family: GlucoPRISM and the zero-shot baselines.

    python significance_transfer.py --metric auc
"""
from __future__ import annotations

import os as _os
from pathlib import Path as _P
ROOT = _P(_os.environ.get("GLUCOPRISM_ROOT", _P(__file__).resolve().parents[2]))
OUTDIR = _P(_os.environ.get("GLUCOPRISM_OUT", ROOT / "artifacts"))

import argparse

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

CONFIRMATORY = {"glucoprism:zTzS", "MantisV2", "Mantis", "CGMformer", "MOMENT-small",
                "MOMENT-large", "Chronos-2", "Chronos-2-small"}


def cliffs(x, y):
    x, y = np.asarray(x), np.asarray(y)
    gt = sum(a > b for a in x for b in y)
    lt = sum(a < b for a in x for b in y)
    return (gt - lt) / (len(x) * len(y))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rows", type=_P, default=OUTDIR / "transfer_directions.csv")
    ap.add_argument("--reference", default="glucofm:native")
    ap.add_argument("--family", default="confirmatory", choices=["confirmatory", "all"])
    ap.add_argument("--metric", default="auc", choices=["auc", "pr"])
    a = ap.parse_args()

    df = pd.read_csv(a.rows)
    df["arm"] = df.run.str.replace(r"-s\d+(?=:|$)", "", regex=True)
    g = df.groupby(["arm", "src", "tgt", "task"])[a.metric].mean()
    ref = g.xs(a.reference, level="arm")
    arms = [m for m in g.index.get_level_values(0).unique() if m != a.reference]
    if a.family == "confirmatory":
        arms = [m for m in arms if m in CONFIRMATORY]

    rows = []
    for arm in arms:
        v = g.xs(arm, level="arm")
        idx = v.index.intersection(ref.index)
        x, y = v[idx].to_numpy(float), ref[idx].to_numpy(float)
        try:
            p = wilcoxon(x, y).pvalue
        except ValueError:
            p = 1.0
        rows.append(dict(model=arm, n=len(idx), mean_delta=(x - y).mean(), wins=int((x > y).sum()),
                         p_raw=p, cliffs=cliffs(x, y)))
    r = pd.DataFrame(rows).sort_values("p_raw").reset_index(drop=True)
    k = len(r)
    r["p_holm"] = np.maximum.accumulate([min(1.0, (k - i) * p) for i, p in enumerate(r.p_raw)])
    print(f"Paired Wilcoxon over directions against {a.reference}, Holm over k={k}\n")
    print(r.round(4).to_string(index=False))
    out = OUTDIR / f"significance_transfer_{a.metric}.csv"
    r.to_csv(out, index=False)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()

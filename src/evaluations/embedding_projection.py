"""Two-dimensional UMAP projections of frozen representations (Figure 11).

Same windows for every encoder: (a) diabetes status on CGMacros (Libre),
(b) insulin resistance on CGMacros (Dexcom), (c) glucotype on Hall,
(d) beta-cell dysfunction on Stanford, and (e) the same Stanford labels with a
label-supervised projection, which separates classes by construction.

Settings: StandardScaler fitted on each panel's windows; UMAP with 15
neighbours, min_dist 0.1, Euclidean metric, random_state 0, one thread;
supervised panel uses categorical targets with target_weight 0.5.

    python src/evaluations/embedding_projection.py --models glucofm glucoprism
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
import pandas as pd

from cgmkit import encoders
from cgmkit.eval.transfer import labels

PANELS = [("cgmacros", "libre", "diabetes_3class", False, "(a) Diabetes", "CGMacros (Libre)",
           ["Normal", "Prediabetes", "T2D"]),
          ("cgmacros", "dexcom", "ir", False, "(b) IR", "CGMacros (Dexcom)", ["IS", "IR"]),
          ("hall", None, "glucotype", False, "(c) Glucotype", "Hall", ["Normal", "Severe"]),
          ("stanford", None, "beta_cell", False, r"(d) $\beta$-cell", "Stanford", ["Normal", "Dysfunction"]),
          ("stanford", None, "beta_cell", True, r"(e) $\beta$-cell (supervised)", "Stanford",
           ["Normal", "Dysfunction"])]
NAMES = {"glucoprism": "GlucoPRISM", "glucofm": "GlucoFM", "cgm_jepa": "CGM-JEPA",
         "x_cgm_jepa": "X-CGM-JEPA", "gluformer": "GluFormer-tiny", "cgmformer": "CGMformer"}


def project(x, y, supervised):
    import umap
    from sklearn.preprocessing import StandardScaler
    reducer = umap.UMAP(n_components=2, n_neighbors=15, min_dist=.1, metric="euclidean", random_state=0,
                        transform_seed=0, n_jobs=1, target_metric="categorical", target_weight=.5)
    return reducer.fit_transform(StandardScaler().fit_transform(x), y=y if supervised else None)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--models", nargs="+", default=["glucofm", "glucoprism"], choices=encoders.MODELS)
    ap.add_argument("--readout", default="zTzS", help="GlucoPRISM readout (default: filtered)")
    ap.add_argument("--out", type=_P, default=OUTDIR / "embedding_projection")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    shards = {c: encoders.load_cohort(c) for c in ("cgmacros", "hall", "stanford")}
    fig, axes = plt.subplots(len(a.models), len(PANELS), figsize=(16, 4 * len(a.models)), squeeze=False)
    records = []
    for row, model in enumerate(a.models):
        readout = a.readout if model == "glucoprism" else "native"
        emb = {c: encoders.embed(model, s["glucose"], s["mask"], s["start_idx"])[readout] for c, s in shards.items()}
        for col, (cohort, device, task, supervised, title, subtitle, names) in enumerate(PANELS):
            shard = shards[cohort]
            subjects = shard["subject"].astype(str)
            y = labels(cohort)[task].reindex(subjects).to_numpy(float)
            keep = np.isfinite(y)
            if device is not None:
                keep &= shard["device"].astype(str) == device
            idx = np.flatnonzero(keep)
            xy = project(emb[cohort][idx], y[idx].astype(int), supervised)
            ax = axes[row, col]
            for c, color in enumerate(["#2787c0", "#f08c38", "#3ba757"][:len(names)]):
                sel = y[idx] == c
                ax.scatter(xy[sel, 0], xy[sel, 1], s=5, alpha=.72, linewidths=0, color=color, label=names[c])
            ax.set_title(f"{NAMES[model]}: {subtitle}", fontsize=10)
            ax.set_xlabel(title, fontsize=10)
            ax.set_xticks([]), ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.legend(loc="upper center", bbox_to_anchor=(.5, -.08), frameon=False, fontsize=7, markerscale=1.3)
            records += [{"model": model, "panel": col + 1, "cohort": cohort, "task": task,
                         "supervised": supervised, "window": int(i), "subject": subjects[i],
                         "label": int(y[i]), "umap1": float(p[0]), "umap2": float(p[1])}
                        for i, p in zip(idx, xy)]
    fig.tight_layout()
    fig.savefig(a.out / "embedding_projection.png", dpi=220, bbox_inches="tight")
    pd.DataFrame(records).to_csv(a.out / "embedding_projection.csv", index=False)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()

"""Seven-day GMI threshold rule against a frozen encoder (Table 44).

Uses the fixed multi-day anchors of `multiday_observation.py`. The rule
computes GMI = 3.31 + 0.02392 x mean glucose (mg/dL) over every observed
reading of the subject's anchor days (both sensors for CGMacros fused) and
thresholds it at 5.7% (Stanford) or 5.7% / 6.4% (CGMacros, three classes). The
encoder represents a subject by the mean of its daily embeddings over all
anchor days and is scored by out-of-fold macro-F1 over ten repeats of
stratified five-fold subject cross-validation (mean and Student-t 95% interval).

    python src/evaluations/gmi_rule_comparison.py
"""
from __future__ import annotations

import os as _os, sys as _sys
from pathlib import Path as _P
ROOT = _P(_os.environ.get("GLUCOPRISM_ROOT", _P(__file__).resolve().parents[2]))
OUTDIR = _P(_os.environ.get("GLUCOPRISM_OUT", ROOT / "artifacts"))
for _p in (ROOT / "src" / "core", ROOT / "baselines", ROOT / "src" / "core" / "released_model",
           _P(__file__).resolve().parent):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import argparse

import numpy as np
import pandas as pd

from cgmkit import encoders
from cgmkit.eval.fewshot import metrics
from multiday_observation import KMAX, REPEATS, ci, folds, oof, select_anchors, subject_days

CELLS = [("stanford", "dexcom", "diabetes"), ("cgmacros", "dexcom", "diabetes_3class"),
         ("cgmacros", "libre", "diabetes_3class"), ("cgmacros", "fused", "diabetes_3class")]


def gmi_class(cohort: str, gmi: np.ndarray) -> np.ndarray:
    return np.digitize(gmi, [5.7, 6.4]) if cohort == "cgmacros" else (gmi >= 5.7).astype(int)


def main():
    from sklearn.metrics import f1_score
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--models", nargs="+", default=["glucoprism"], choices=encoders.MODELS)
    ap.add_argument("--readout", default="zTzS", help="GlucoPRISM readout (default: filtered)")
    ap.add_argument("--checkpoint", default=None, help="GlucoPRISM training checkpoint instead of the release")
    ap.add_argument("--out", type=_P, default=OUTDIR / "gmi_rule")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    shards = {c: encoders.load_cohort(c) for c in KMAX}
    anchors = select_anchors(shards)
    rows = []
    for model in a.models:
        readout = a.readout if model == "glucoprism" else "native"
        emb = {c: encoders.embed(model, shards[c]["glucose"], shards[c]["mask"], shards[c]["start_idx"],
                                 checkpoint=a.checkpoint if model == "glucoprism" else None)[readout]
               for c in ("stanford", "cgmacros")}
        for cohort, device, task in CELLS:
            subjects, X, y, mean_glucose = subject_days(anchors, cohort, device, task, emb[cohort], shards[cohort])
            classes = np.unique(y)
            rule = gmi_class(cohort, 3.31 + 0.02392 * mean_glucose)
            z = X.mean(1)
            f1 = [100 * metrics(y, oof(z, y, folds(y, r), classes), classes)["macro_f1"] for r in range(REPEATS)]
            mean, lo, hi = ci(f1)
            gmi_f1 = 100 * f1_score(y, rule, labels=classes, average="macro", zero_division=0)
            rows.append({"model": model, "readout": readout, "cohort": cohort, "device": device,
                         "n_subjects": len(y), "gmi_rule_macro_f1": gmi_f1, "model_macro_f1": mean,
                         "model_lo": lo, "model_hi": hi, "delta": mean - gmi_f1})
    table = pd.DataFrame(rows)
    table.to_csv(a.out / "gmi_rule_comparison.csv", index=False)
    print(table.round(2).to_string(index=False))
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()

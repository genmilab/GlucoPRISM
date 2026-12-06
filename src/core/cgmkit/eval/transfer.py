"""Cross-cohort transfer protocol (twelve directions).

Six ordered pairs of CGMacros, Stanford and Hall, for diabetes risk and insulin
resistance. One L2 logistic regression (C=1, lbfgs, max_iter=1000, seed 0) is
fitted on every labelled source window after a StandardScaler fitted on the
source only, and scored once on every labelled target window. Target labels are
used for scoring only. CGMacros' three-class diabetes label is collapsed to
binary risk (prediabetes and type 2 diabetes positive). ECE uses ten
equal-width bins on the positive-class probability.
"""
from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pandas as pd

from cgmkit.encoders import PROCESSED

COHORTS = ("cgmacros", "stanford", "hall")
TASKS = ("diabetes", "ir")
DIRECTIONS = [(s, t, k) for s, t in itertools.permutations(COHORTS, 2) for k in TASKS]

_LABELS: dict[str, pd.DataFrame] = {}


def labels(cohort: str, root: Path = PROCESSED) -> pd.DataFrame:
    if cohort not in _LABELS:
        d = pd.read_csv(Path(root) / f"{cohort}_labels.csv")
        d["subject"] = d["subject"].astype(str)
        _LABELS[cohort] = d.set_index("subject")
    return _LABELS[cohort]


def binary_labels(cohort: str, task: str, subjects) -> tuple[np.ndarray, np.ndarray]:
    column = "diabetes_3class" if (cohort == "cgmacros" and task == "diabetes") else task
    y = labels(cohort)[column].reindex(np.asarray(subjects).astype(str)).to_numpy(float).copy()
    ok = np.isfinite(y)
    if column == "diabetes_3class":
        y[ok] = (y[ok] > 0).astype(float)
    return y, ok


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (p > lo) & (p <= hi)
        if sel.any():
            total += sel.mean() * abs(y[sel].mean() - p[sel].mean())
    return float(total)


def score(y: np.ndarray, p: np.ndarray) -> dict:
    from sklearn.metrics import average_precision_score, roc_auc_score
    return {"auc": 100 * roc_auc_score(y, p), "pr": 100 * average_precision_score(y, p),
            "ece": ece(y, p), "brier": float(((p - y) ** 2).mean()), "n": int(len(y))}


def transfer(features: dict, subjects: dict, target_subsets: dict | None = None) -> list[dict]:
    """features, subjects: cohort -> window array / subject ids.

    `target_subsets` maps a target cohort to {name: subject ids}; each direction
    into that cohort is additionally scored on those participants only.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    rows = []
    for src, tgt, task in DIRECTIONS:
        ys, ks = binary_labels(src, task, subjects[src])
        yt, kt = binary_labels(tgt, task, subjects[tgt])
        scaler = StandardScaler().fit(features[src][ks])
        clf = LogisticRegression(penalty="l2", C=1.0, solver="lbfgs", max_iter=1000, random_state=0)
        clf.fit(scaler.transform(features[src][ks]), ys[ks].astype(int))
        p = clf.predict_proba(scaler.transform(features[tgt][kt]))[:, list(clf.classes_).index(1)]
        y = yt[kt].astype(int)
        rows.append({"src": src, "tgt": tgt, "task": task, "subset": "all",
                     "n_src": int(ks.sum()), **score(y, p)})
        for name, keep in (target_subsets or {}).get(tgt, {}).items():
            sel = np.isin(np.asarray(subjects[tgt]).astype(str)[kt], list(keep))
            rows.append({"src": src, "tgt": tgt, "task": task, "subset": name,
                         "n_src": int(ks.sum()), **score(y[sel], p[sel])})
    return rows


def cohort_subjects(cohorts=COHORTS) -> dict[str, np.ndarray]:
    out = {}
    for c in cohorts:
        with np.load(PROCESSED / f"{c}_ds.npz", allow_pickle=True) as z:
            out[c] = z["subject"].astype(str)
    return out

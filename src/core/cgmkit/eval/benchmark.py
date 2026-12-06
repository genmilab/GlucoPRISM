"""Within-cohort benchmark on the frozen folds: 14 task-cohort cells, two levels.

Window level: L2 logistic regression on every labelled window, 5-fold
subject-grouped cross-validation repeated 10 times on `splits_frozen.json`.
Subject level: each subject's windows are summarised by the mean, SD, 10th and
90th percentile of every coordinate, then probed on the same folds.
"""
from __future__ import annotations

import json

import numpy as np

from cgmkit.encoders import PROCESSED
from cgmkit.eval.aggregate import _group_slices, agg_rich
from cgmkit.eval.probe import _align_proba, _metrics, glucofm_probe
from cgmkit.eval.transfer import labels

COHORTS = ("cgmacros", "shanghait2dm", "stanford", "hall")


def frozen_cells() -> dict:
    return json.loads((PROCESSED / "splits_frozen.json").read_text())["cells"]


def within_cohort(features: dict, subjects: dict, levels=("window", "subject")) -> list[dict]:
    """features, subjects: cohort -> window array / subject ids. Scores in percent."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    rows = []
    for cell in frozen_cells().values():
        cohort, task, folds = cell["dataset"], cell["task"], cell["folds"]
        series = labels(cohort)[task]
        groups = np.asarray(subjects[cohort]).astype(str)
        y_all = series.reindex(groups).to_numpy(float)
        keep = np.isfinite(y_all)
        X, g, y = features[cohort][keep], groups[keep], y_all[keep].astype(int)
        if "window" in levels:
            r = glucofm_probe(X, y, g, splits=folds)
            rows.append({"level": "window", "cohort": cohort, "task": task,
                         "pr": 100 * r.pr_auc, "auc": 100 * r.roc_auc, "f1": 100 * r.macro_f1})
        if "subject" in levels:
            uniq, idx = _group_slices(g)
            A = agg_rich(X, idx)
            by_subject = series.dropna().to_dict()
            yv = np.array([int(by_subject[u]) for u in uniq])
            classes = np.unique(yv)
            pr, auc, f1 = [], [], []
            for repeat in folds:
                for test_subjects in repeat:
                    te = np.isin(uniq, np.asarray(test_subjects, dtype=str))
                    tr = ~te
                    if not tr.any() or not te.any() or len(np.unique(yv[tr])) < 2:
                        continue
                    scaler = StandardScaler().fit(A[tr])
                    clf = LogisticRegression(solver="lbfgs", max_iter=1000, random_state=0)
                    clf.fit(scaler.transform(A[tr]), yv[tr])
                    a, p, f = _metrics(yv[te], _align_proba(clf, scaler.transform(A[te]), classes), classes)
                    auc.append(a), pr.append(p), f1.append(f)
            rows.append({"level": "subject", "cohort": cohort, "task": task,
                         "pr": 100 * np.nanmean(pr), "auc": 100 * np.nanmean(auc),
                         "f1": 100 * np.nanmean(f1)})
    return rows

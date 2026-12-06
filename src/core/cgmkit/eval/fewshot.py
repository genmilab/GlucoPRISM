"""Stratified subject folds, few-shot support draws and the window-level probe.

Folds: for each task-cohort cell, `StratifiedKFold(5, shuffle=True,
random_state=repeat)` over the cell's unique subjects stratified by subject
label, for repeats 0-9. Every model uses the same folds and support draws.

Support draws (Li et al., 2026): with `subjects` budget K, exactly K training
subjects per class and all their windows; with `observations` fraction f, every
training subject and max(1, ceil(n f)) of its windows. The draw seed is the
first 16 hex digits of SHA-256 over [cohort, task, repeat, fold, regime,
budget, draw].
"""
from __future__ import annotations

import hashlib
import json
import warnings

import numpy as np

from cgmkit.data.labels import TASK_MATRIX
from cgmkit.eval.transfer import labels

BUDGETS = ([("subjects", k) for k in (1, 2, 3, 4, 5)]
           + [("observations", f) for f in (.01, .05, .1, .2, .3, .4, .5)])
REPEATS, FOLDS, DRAWS = 10, 5, 5
CELLS = [(c, t) for c, tasks in TASK_MATRIX.items() for t in tasks]


def digest(value) -> str:
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode()).hexdigest()


def labelled(cohort: str, task: str, subjects: np.ndarray):
    """(window indices, subject ids, integer labels) of the labelled windows."""
    groups = np.asarray(subjects).astype(str)
    y = labels(cohort)[task].reindex(groups).to_numpy(float)
    ids = np.flatnonzero(np.isfinite(y))
    return ids, groups[ids], y[ids].astype(int)


def stratified_folds(groups: np.ndarray, y: np.ndarray, repeats: int = REPEATS) -> list[dict]:
    from sklearn.model_selection import StratifiedKFold
    subjects = np.unique(groups)
    subject_y = np.array([y[groups == u][0] for u in subjects])
    folds = []
    for repeat in range(repeats):
        splitter = StratifiedKFold(FOLDS, shuffle=True, random_state=repeat)
        for fold, (tr, te) in enumerate(splitter.split(subjects, subject_y)):
            folds.append({"repeat": repeat, "fold": fold,
                          "train_subjects": subjects[tr], "test_subjects": subjects[te]})
    return folds


def support(cohort, task, groups, y, classes, split, regime, budget, draw):
    """(support window positions, test window positions) within the labelled windows."""
    train = np.isin(groups, split["train_subjects"])
    test = np.flatnonzero(np.isin(groups, split["test_subjects"]))
    seed = int(digest([cohort, task, split["repeat"], split["fold"], regime, budget, draw])[:16], 16)
    rng = np.random.default_rng(seed)
    chosen = []
    if regime == "subjects":
        for cls in classes:
            pool = np.unique(groups[train & (y == cls)])
            if len(pool) < budget:
                raise ValueError(f"{cohort}/{task}: fewer than {budget} subjects in class {cls}")
            picked = rng.choice(pool, int(budget), replace=False)
            chosen.extend(np.flatnonzero(np.isin(groups, picked)).tolist())
    else:
        for subject in sorted(split["train_subjects"]):
            ix = np.flatnonzero(train & (groups == subject))
            chosen.extend(rng.choice(ix, max(1, int(np.ceil(len(ix) * budget))), replace=False).tolist())
    return np.array(sorted(chosen), dtype=int), test


def fit_predict(x_train, y_train, x_test, classes) -> np.ndarray:
    """StandardScaler on the training rows, L2 logistic regression (C=1, lbfgs)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler().fit(x_train)
    clf = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000, random_state=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clf.fit(scaler.transform(x_train), y_train)
    p = clf.predict_proba(scaler.transform(x_test))
    aligned = np.zeros((len(x_test), len(classes)))
    for i, c in enumerate(clf.classes_):
        aligned[:, list(classes).index(c)] = p[:, i]
    return aligned


def metrics(y, proba, classes) -> dict:
    """ROC-AUC and PR-AUC (one-vs-rest macro for multiclass) and macro-F1."""
    from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
    y, classes = np.asarray(y), np.asarray(classes)
    f1 = float(f1_score(y, classes[proba.argmax(1)], labels=classes, average="macro", zero_division=0))
    if len(classes) == 2:
        b = (y == classes[1]).astype(int)
        roc = float(roc_auc_score(b, proba[:, 1])) if len(np.unique(b)) == 2 else np.nan
        pr = float(average_precision_score(b, proba[:, 1])) if b.sum() else np.nan
    else:
        rocs, prs = [], []
        for j, c in enumerate(classes):
            b = (y == c).astype(int)
            if 0 < b.sum() < len(b):
                rocs.append(roc_auc_score(b, proba[:, j]))
            if b.sum():
                prs.append(average_precision_score(b, proba[:, j]))
        roc = float(np.mean(rocs)) if rocs else np.nan
        pr = float(np.mean(prs)) if prs else np.nan
    return {"roc_auc": roc, "pr_auc": pr, "macro_f1": f1}


def full_probe(x_cell, groups, y, classes, folds) -> list[dict]:
    """Every training window, the 50 stratified folds; one row per fold."""
    rows = []
    for split in folds:
        tr = np.isin(groups, split["train_subjects"])
        te = np.isin(groups, split["test_subjects"])
        p = fit_predict(x_cell[tr], y[tr], x_cell[te], classes)
        rows.append({"repeat": split["repeat"], "fold": split["fold"], **metrics(y[te], p, classes)})
    return rows


def summarise(frame, keys: list[str]):
    """Mean over folds per cell, then over the 14 cells, in percent; SD over repeats."""
    m = ["pr_auc", "roc_auc", "macro_f1"]
    cell = frame.groupby(keys + ["cohort", "task"])[m].mean().reset_index()
    avg = cell.groupby(keys)[m].mean() * 100
    rep = (frame.groupby(keys + ["repeat", "cohort", "task"])[m].mean()
           .groupby(keys + ["repeat"]).mean() * 100)
    sd = rep.groupby(keys).std().add_suffix("_sd")
    return avg.join(sd).reset_index(), cell

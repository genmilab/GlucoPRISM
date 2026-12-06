"""Fitted device erasure (INLP, LEACE) and the paired-device probe.

Erasers follow the INLP arm of the paper: a StandardScaler and the eraser are
fitted on all CGMacros windows from both sensors with Dexcom/Libre labels, then
applied to every cohort. For CGMacros-target transfer directions the eraser
therefore sees target inputs, never target clinical labels.
"""
from __future__ import annotations

import numpy as np


def inlp(X: np.ndarray, d: np.ndarray, iterations: int = 8):
    """Iterative nullspace projection (Ravfogel et al., 2020)."""
    from sklearn.linear_model import LogisticRegression
    dim = X.shape[1]
    P = np.eye(dim)
    Xw = X.copy()
    for _ in range(iterations):
        w = LogisticRegression(max_iter=1000, random_state=0).fit(Xw, d).coef_[0]
        norm = np.linalg.norm(w)
        if norm < 1e-9:
            break
        w = w / norm
        P = (np.eye(dim) - np.outer(w, w)) @ P
        Xw = X @ P.T
    return lambda Z: Z @ P.T


def leace(X: np.ndarray, d: np.ndarray):
    """Closed-form LEACE for a binary concept (Belrose et al., 2023).

    x' = x - W^+ Q Q^T W (x - mu), with W the whitening map and Q the unit
    direction of the whitened cross-covariance.
    """
    X = np.asarray(X, np.float64)
    mu = X.mean(0)
    Xc = X - mu
    z = (d - d.mean()).astype(np.float64)[:, None]
    evals, evecs = np.linalg.eigh(Xc.T @ Xc / len(X))
    keep = evals > evals.max() * len(X) * np.finfo(np.float64).eps
    W = (evecs[:, keep] / np.sqrt(evals[keep])) @ evecs[:, keep].T
    W_pinv = (evecs[:, keep] * np.sqrt(evals[keep])) @ evecs[:, keep].T
    u = W @ (Xc.T @ z / len(X))
    Q = u / np.linalg.norm(u)
    P = W_pinv @ Q @ Q.T @ W
    return lambda Z: Z - (Z - mu) @ P.T


def erase_device(features: dict, cgmacros_device: np.ndarray, method: str) -> dict:
    """Fit on all CGMacros windows (Libre = 1) and apply to every cohort."""
    from sklearn.preprocessing import StandardScaler
    fit = {"inlp": inlp, "leace": leace}[method]
    scaler = StandardScaler().fit(features["cgmacros"])
    eraser = fit(scaler.transform(features["cgmacros"]), (cgmacros_device == "libre").astype(int))
    return {c: eraser(scaler.transform(x)) for c, x in features.items()}


def device_probe(X: np.ndarray, device: np.ndarray, subjects: np.ndarray) -> float:
    """Dexcom vs Libre AUROC on real CGMacros windows, participant-grouped 5-fold."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import StandardScaler
    y = (np.asarray(device) == "libre").astype(int)
    p = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(X, y, subjects):
        scaler = StandardScaler().fit(X[tr])
        clf = LogisticRegression(max_iter=2000, random_state=0).fit(scaler.transform(X[tr]), y[tr])
        p[te] = clf.predict_proba(scaler.transform(X[te]))[:, 1]
    return 100 * roc_auc_score(y, p)

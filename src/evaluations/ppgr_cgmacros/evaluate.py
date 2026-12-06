"""Step 3 of the CGMacros postprandial-response evaluation: MLP heads.

Dexcom and Libre are modelled separately with the same two-hidden-layer MLP
(128-64, ReLU, dropout 0.1; Adam lr 1e-3, weight decay 1e-4, L1 loss, 200
epochs, batch 256) at their native target cadences, on five subject-disjoint
folds shared by every model and stage. The frozen representation is combined
cumulatively with one hour of pre-meal CGM, meal nutrition, fasting glucose,
and BMI plus diabetes status. Endpoints are mean absolute errors of the
trajectory, positive incremental AUC, peak rise and peak time. Each probe seed
initialises the heads of all five folds; results are mean and SD over ten
probe seeds, per sensor and as the equal-weight two-sensor average.

    python src/evaluations/ppgr_cgmacros/evaluate.py
"""
from __future__ import annotations

import os as _os, sys as _sys
from pathlib import Path as _P
ROOT = _P(_os.environ.get("GLUCOPRISM_ROOT", _P(__file__).resolve().parents[3]))
OUTDIR = _P(_os.environ.get("GLUCOPRISM_OUT", ROOT / "artifacts"))

import argparse

import numpy as np
import pandas as pd
import torch
from torch import nn

NATIVE = {"dexcom": 5, "libre": 15}
NSTEPS = {"dexcom": 24, "libre": 8}
NPRE = {"dexcom": 12, "libre": 4}
STAGES = ["Frozen representation", "+ 1 h pre-meal CGM", "+ Meal nutrition",
          "+ Fasting glucose", "+ BMI + diabetes status"]
ENDPOINTS = ["trajectory_mgdl", "pos_iauc_mgdl_h", "peak_rise_mgdl", "peak_time_min"]


def subject_folds(subjects: np.ndarray, n_splits: int = 5, seed: int = 0) -> list[list[str]]:
    uniq = np.array(sorted(set(subjects.tolist())))
    perm = np.random.RandomState(seed).permutation(len(uniq))
    return [uniq[perm[i::n_splits]].tolist() for i in range(n_splits)]


class MLP(nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, 128), nn.ReLU(), nn.Dropout(.1),
                                 nn.Linear(128, 64), nn.ReLU(), nn.Dropout(.1), nn.Linear(64, d_out))

    def forward(self, x):
        return self.net(x)


def endpoints(traj: np.ndarray, device: str) -> np.ndarray:
    """Positive iAUC (mg/dL h), peak rise (mg/dL) and peak time (min) per row."""
    trapezoid = getattr(np, "trapezoid", None) or np.trapz
    iauc = trapezoid(np.clip(traj, 0, None), dx=NATIVE[device] / 60.0, axis=1)
    return np.stack([iauc, traj.max(1), (traj.argmax(1) + 1.0) * NATIVE[device]], 1)


def predict(X, Y, subjects, folds, seed, epochs=200):
    """Out-of-fold predictions for one probe seed."""
    P = np.zeros_like(Y)
    for fi, test_subjects in enumerate(folds):
        te = np.isin(subjects, test_subjects)
        tr = ~te
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        xtr = torch.tensor((X[tr] - mu) / sd, dtype=torch.float32)
        ytr = torch.tensor(Y[tr], dtype=torch.float32)
        torch.manual_seed(seed + 1000 * fi)
        model = MLP(X.shape[1], Y.shape[1])
        opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
        model.train()
        for _ in range(epochs):
            order = torch.randperm(len(xtr))
            for i in range(0, len(xtr), 256):
                b = order[i:i + 256]
                opt.zero_grad()
                nn.functional.l1_loss(model(xtr[b]), ytr[b]).backward()
                opt.step()
        model.eval()
        with torch.no_grad():
            P[te] = model(torch.tensor((X[te] - mu) / sd, dtype=torch.float32)).numpy()
    return P


def errors(P, Y, device):
    e = np.abs(endpoints(P, device) - endpoints(Y, device)).mean(0)
    return [float(np.abs(P - Y).mean()), *map(float, e)]


def features(d, sel, stage, emb):
    device = d["device"][sel][0]
    parts = [emb[sel]]
    if stage >= 1:
        parts += [d["premeal_traj"][sel][:, :NPRE[device]], d["premeal_glucose"][sel][:, None]]
    if stage >= 2:
        parts += [np.stack([d[c][sel] for c in ("carbs", "protein", "fat", "fiber", "calories")], 1)]
    if stage >= 3:
        parts += [d["fasting_glucose"][sel][:, None]]
    if stage >= 4:
        parts += [d["bmi"][sel][:, None], d["dm_status"][sel][:, None]]
    return np.nan_to_num(np.concatenate(parts, 1).astype(np.float64))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--models", nargs="+", default=None, help="default: every embedded model")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--out", type=_P, default=OUTDIR / "ppgr")
    a = ap.parse_args()
    d = np.load(a.out / "ppgr_windows.npz", allow_pickle=True)
    E = np.load(a.out / "ppgr_embeddings.npz")
    paired = d["paired"].astype(bool)
    folds = subject_folds(d["subject"][paired])
    rows = []
    for model in a.models or list(E.files):
        for stage, stage_name in enumerate(STAGES):
            for device in ("dexcom", "libre"):
                sel = paired & (d["device"] == device)
                X = features(d, sel, stage, E[model])
                Y = d["delta"][sel][:, :NSTEPS[device]]
                for seed in range(a.seeds):
                    P = predict(X, Y, d["subject"][sel], folds, seed, a.epochs)
                    rows.append({"model": model, "stage": stage_name, "device": device, "seed": seed,
                                 **dict(zip(ENDPOINTS, errors(P, Y, device)))})
            done = pd.DataFrame(rows)
            last = done[(done.model == model) & (done.stage == stage_name)]
            print(f"{model:<14}{stage_name:<24}" + "  ".join(
                f"{k}={last[k].mean():.2f}" for k in ENDPOINTS), flush=True)
    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(a.out / "ppgr_per_seed.csv", index=False)
    by_device = per_seed.groupby(["model", "stage", "device"], sort=False)[ENDPOINTS].agg(["mean", "std"])
    by_device.to_csv(a.out / "ppgr_by_sensor.csv")
    averaged = (per_seed.groupby(["model", "stage", "seed"], sort=False)[ENDPOINTS].mean()
                .groupby(["model", "stage"], sort=False).mean())
    averaged.to_csv(a.out / "ppgr_sensor_averaged.csv")
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()

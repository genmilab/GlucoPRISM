"""Multi-day observation (Figures 12 and 13), following Li et al. (2026).

Anchors are fixed before any model is scored and use no labels. From the
quality-filtered daily windows, adjacent days are windows of the same subject,
device and preprocessing segment whose start times differ by 23-25 h. Each
subject's anchor is the earliest run of Kmax adjacent days (Kmax = 4 for Hall,
7 otherwise). CGMacros requires Dexcom and Libre runs whose day-d windows start
within 12 h of each other; the same days serve the Dexcom, Libre and fused
(per-day mean of both sensors) evaluations.

For every K and every start of K consecutive anchor days, a subject is the mean
(Figure 12) or the concatenated mean and max (Figure 13) of its daily
embeddings. Ten repeats of stratified five-fold subject cross-validation give
one out-of-fold prediction per subject and start; scores are averaged over
starts within a repeat. Changes are paired PR-AUC(K) - PR-AUC(1) per repeat,
with Student-t 95% intervals over the ten repeats.

    python src/evaluations/multiday_observation.py --models glucoprism glucofm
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
from cgmkit.eval.fewshot import fit_predict, metrics
from cgmkit.eval.transfer import labels

KMAX = {"cgmacros": 7, "stanford": 7, "hall": 4, "shanghait2dm": 7}
DEVICES = {"cgmacros": ("dexcom", "libre"), "stanford": ("dexcom",),
           "hall": ("dexcom",), "shanghait2dm": ("libre",)}
PAIR_HOURS = 12.0
CELLS = ([("cgmacros", d, t) for d in ("dexcom", "libre", "fused") for t in ("diabetes_3class", "ir")]
         + [("shanghait2dm", "libre", "ir"), ("stanford", "dexcom", "beta_cell"),
            ("stanford", "dexcom", "diabetes"), ("stanford", "dexcom", "ir"),
            ("hall", "dexcom", "diabetes"), ("hall", "dexcom", "glucotype"), ("hall", "dexcom", "ir")])
REPEATS = 10


def _runs(frame: pd.DataFrame, k: int):
    """Every start of k adjacent days: (start time, shard indices, day start times)."""
    frame = frame.sort_values("t")
    t, seg, idx = frame.t.to_numpy(), frame.segment.to_numpy(), frame["index"].to_numpy()
    hours = np.diff(t) / np.timedelta64(1, "h")
    adjacent = (hours >= 23) & (hours <= 25) & (seg[1:] == seg[:-1])
    return [(t[i], [int(j) for j in idx[i:i + k]], list(t[i:i + k]))
            for i in range(len(frame) - k + 1) if adjacent[i:i + k - 1].all()]


def select_anchors(shards: dict) -> dict:
    """cohort -> {subject: {device: [shard index per day]}}; no labels are read."""
    anchors = {}
    for cohort, k in KMAX.items():
        z = shards[cohort]
        frame = pd.DataFrame({"index": np.arange(len(z["subject"])), "subject": z["subject"].astype(str),
                              "device": z["device"].astype(str), "segment": z["segment"].astype(int),
                              "t": pd.to_datetime(z["start_time"].astype(str))})
        chosen = {}
        for subject in sorted(frame.subject.unique()):
            rows = frame[frame.subject == subject]
            runs = {d: _runs(rows[rows.device == d], k) for d in DEVICES[cohort]}
            if any(not r for r in runs.values()):
                continue
            if len(DEVICES[cohort]) == 1:
                (device,) = DEVICES[cohort]
                chosen[subject] = {device: runs[device][0][1]}
                continue
            best = None
            for ds, di, dt in runs["dexcom"]:
                for ls, li, lt in runs["libre"]:
                    gap = max(abs((a - b) / np.timedelta64(1, "h")) for a, b in zip(dt, lt))
                    if gap <= PAIR_HOURS and (best is None or min(ds, ls) < best[0]):
                        best = (min(ds, ls), di, li)
            if best is not None:
                chosen[subject] = {"dexcom": best[1], "libre": best[2]}
        anchors[cohort] = chosen
    return anchors


def subject_days(anchors, cohort, device, task, embedding, shard):
    """(subjects, subject x day x dim array, labels, mean observed glucose)."""
    table = labels(cohort)
    g, m = np.asarray(shard["glucose"], float), np.asarray(shard["mask"], float) > 0
    sensors = ("dexcom", "libre") if device == "fused" else (device,)
    subjects, X, y, means = [], [], [], []
    for subject, days in sorted(anchors[cohort].items()):
        value = table[task].get(subject, np.nan)
        if not np.isfinite(value):
            continue
        X.append(np.stack([np.mean([embedding[days[s][d]] for s in sensors], axis=0)
                           for d in range(KMAX[cohort])]))
        idx = [i for s in sensors for i in days[s]]
        means.append(float(g[idx][m[idx]].mean()))
        subjects.append(subject), y.append(int(value))
    return subjects, np.asarray(X), np.asarray(y), np.asarray(means)


def folds(y, repeat):
    from sklearn.model_selection import StratifiedKFold
    return list(StratifiedKFold(5, shuffle=True, random_state=repeat).split(np.zeros(len(y)), y))


def pooled(X, start, k, pooling):
    days = X[:, start:start + k]
    z = days.mean(1)
    return np.concatenate([z, days.max(1)], 1) if pooling == "mean_max" else z


def oof(z, y, splits, classes):
    proba = np.full((len(y), len(classes)), np.nan)
    for tr, te in splits:
        proba[te] = fit_predict(z[tr], y[tr], z[te], classes)
    return proba


def ci(values):
    from scipy.stats import t
    v = np.asarray(values, float)
    half = float(t.ppf(.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)))
    return float(v.mean()), float(v.mean()) - half, float(v.mean()) + half


def evaluate(anchors, embeddings, shards, model, readout):
    rows = []
    for cohort, device, task in CELLS:
        subjects, X, y, _ = subject_days(anchors, cohort, device, task, embeddings[cohort], shards[cohort])
        classes, kmax = np.unique(y), X.shape[1]
        splits = [folds(y, r) for r in range(REPEATS)]
        for pooling in ("mean", "mean_max"):
            for k in range(1, kmax + 1):
                for r in range(REPEATS):
                    scores = [metrics(y, oof(pooled(X, s, k, pooling), y, splits[r], classes), classes)
                              for s in range(kmax - k + 1)]
                    rows.append({"model": model, "readout": readout, "cohort": cohort, "device": device,
                                 "task": task, "pooling": pooling, "k": k, "repeat": r, "n_subjects": len(y),
                                 **{m: float(np.mean([sc[m] for sc in scores]))
                                    for m in ("pr_auc", "roc_auc", "macro_f1")}})
        print(f"{model}: {cohort}/{device}/{task} ({len(y)} subjects)", flush=True)
    return pd.DataFrame(rows)


def summarise(rep: pd.DataFrame) -> pd.DataFrame:
    keys = ["model", "readout", "cohort", "device", "task", "pooling"]
    out = []
    for key, group in rep.groupby(keys + ["k"], sort=False):
        cell = dict(zip(keys + ["k"], key))
        cur = group.set_index("repeat").sort_index()
        base = rep[(rep[keys] == pd.Series(cell)[keys]).all(axis=1) & (rep.k == 1)].set_index("repeat").sort_index()
        record = dict(cell, n_subjects=int(cur.n_subjects.iloc[0]))
        for metric in ("pr_auc", "roc_auc", "macro_f1"):
            record[metric], record[f"{metric}_lo"], record[f"{metric}_hi"] = ci(100 * cur[metric])
        record["delta_pr_auc"], record["delta_lo"], record["delta_hi"] = ci(100 * (cur.pr_auc - base.pr_auc))
        out.append(record)
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--models", nargs="+", default=["glucoprism", "glucofm"], choices=encoders.MODELS)
    ap.add_argument("--readout", default="zTzS", help="GlucoPRISM readout (default: filtered)")
    ap.add_argument("--checkpoint", default=None, help="GlucoPRISM training checkpoint instead of the release")
    ap.add_argument("--out", type=_P, default=OUTDIR / "multiday")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    shards = {c: encoders.load_cohort(c) for c in KMAX}
    anchors = select_anchors(shards)
    print({c: len(v) for c, v in anchors.items()}, "subjects with an anchor")
    frames = []
    for model in a.models:
        readout = a.readout if model == "glucoprism" else "native"
        emb = {c: encoders.embed(model, s["glucose"], s["mask"], s["start_idx"],
                                 checkpoint=a.checkpoint if model == "glucoprism" else None)[readout]
               for c, s in shards.items()}
        frames.append(evaluate(anchors, emb, shards, model, readout))
    rep = pd.concat(frames, ignore_index=True)
    rep.to_csv(a.out / "multiday_repeats.csv", index=False)
    summary = summarise(rep)
    summary.to_csv(a.out / "multiday_summary.csv", index=False)
    fig12 = summary[(summary.pooling == "mean") & (summary.k > 1)]
    print(fig12.pivot_table(index=["model", "cohort", "device", "task"], columns="k",
                            values="delta_pr_auc").round(1).to_string())
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()

"""Step 1 of the CGMacros postprandial-response evaluation (Tables 10, 41, 42).

Builds meal-anchored windows following Li et al. (2026): a logged meal is kept
if no other meal is logged in the following two hours; the input is the
strictly causal 24 hours before the meal on the 288-point grid (context
coverage at least half of the device's achievable coverage); the target is the
two-hour glucose change relative to the last reading at or before the meal, at
the sensor's native cadence (24 five-minute steps for Dexcom, 8 fifteen-minute
steps for Libre), interpolated only between real readings at most 20 min
(Dexcom) or 45 min (Libre) apart. Meal nutrition, fasting glucose, BMI, lab
HbA1c-derived diabetes status and the last hour of pre-meal CGM are stored for
the cumulative-context stages. Only meals usable on both sensors are scored.

    python src/evaluations/ppgr_cgmacros/build.py
"""
from __future__ import annotations

import os as _os, sys as _sys
from pathlib import Path as _P
ROOT = _P(_os.environ.get("GLUCOPRISM_ROOT", _P(__file__).resolve().parents[3]))
OUTDIR = _P(_os.environ.get("GLUCOPRISM_OUT", ROOT / "artifacts"))
for _p in (ROOT / "src" / "core",):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import argparse
import re

import numpy as np
import pandas as pd

from cgmkit.data.harmonize import RAW, read_cgmacros
from cgmkit.data.windows import achievable_coverage, align_to_grid

PRED_HOURS, CTX_HOURS = 2.0, 24.0
NATIVE = {"dexcom": 5, "libre": 15}
NSTEPS = {"dexcom": 24, "libre": 8}
MIN_COVERAGE_FRAC = 0.50
MAX_GAP_MIN = {"dexcom": 20, "libre": 45}
PREMEAL_MIN = 60


def cgmacros_dir(raw: _P) -> _P:
    return next(p for p in (raw / "cgmacros" / "extracted", raw / "cgmacros") if p.exists())


def read_meals(raw: _P) -> pd.DataFrame:
    rows = []
    for f in sorted(cgmacros_dir(raw).rglob("CGMacros-*.csv")):
        m = re.search(r"CGMacros-(\d+)", f.stem)
        if not m:
            continue
        t = pd.read_csv(f, low_memory=False)
        tcol = next((c for c in t.columns if "timestamp" in c.lower() or c.lower() == "time"), None)
        if tcol is None:
            continue
        ts = pd.to_datetime(t[tcol], errors="coerce")
        carbs = pd.to_numeric(t.get("Carbs"), errors="coerce")
        keep = carbs.notna() & ts.notna()
        if not keep.any():
            continue
        rows.append(pd.DataFrame({
            "subject": f"cgmacros:{int(m.group(1)):03d}", "timestamp": ts[keep].to_numpy(),
            **{c.lower(): pd.to_numeric(t.get(c), errors="coerce")[keep].to_numpy()
               for c in ("Carbs", "Protein", "Fat", "Fiber", "Calories")}}))
    return pd.concat(rows, ignore_index=True).sort_values(["subject", "timestamp"])


def read_bio(raw: _P) -> pd.DataFrame:
    b = pd.read_csv(next(cgmacros_dir(raw).rglob("bio.csv")))
    b.columns = [c.strip() for c in b.columns]
    out = pd.DataFrame({"subject": [f"cgmacros:{int(s):03d}" for s in b["subject"]],
                        "bmi": pd.to_numeric(b["BMI"], errors="coerce"),
                        "fasting_glucose": pd.to_numeric(b["Fasting GLU - PDL (Lab)"], errors="coerce"),
                        "a1c": pd.to_numeric(b["A1c PDL (Lab)"], errors="coerce")})
    out["dm_status"] = np.select([out.a1c >= 6.5, out.a1c >= 5.7], [2, 1], default=0).astype(float)
    return out.set_index("subject")


def sample_native(times, values, t0, offsets_min, max_gap_min):
    """Linear interpolation from real readings only; fails across longer gaps."""
    rel = (times - t0) / np.timedelta64(1, "m")
    order = np.argsort(rel)
    rel, values = rel[order], values[order]
    if len(rel) < 2:
        return None, False
    out = np.full(len(offsets_min), np.nan)
    for i, off in enumerate(offsets_min):
        j = np.searchsorted(rel, off)
        if j == 0:
            if abs(rel[0] - off) < 1e-6:
                out[i] = values[0]
            continue
        if j >= len(rel) or rel[j] - rel[j - 1] > max_gap_min:
            continue
        lo, hi = rel[j - 1], rel[j]
        w = 0.0 if hi == lo else (off - lo) / (hi - lo)
        out[i] = values[j - 1] * (1 - w) + values[j] * w
    return out, bool(np.isfinite(out).all())


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--raw", type=_P, default=RAW, help="folder holding cgmacros/ (default: data/raw)")
    ap.add_argument("--out", type=_P, default=OUTDIR / "ppgr")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    cgm = read_cgmacros(a.raw)
    cgm["timestamp"] = pd.to_datetime(cgm["timestamp"])
    meals, bio = read_meals(a.raw), read_bio(a.raw)

    recs = []
    for sid, mdf in meals.groupby("subject"):
        times = mdf["timestamp"].to_numpy()
        for _, meal in mdf.iterrows():
            t = meal["timestamp"]
            if ((times > np.datetime64(t)) & (times <= np.datetime64(t + pd.Timedelta(hours=PRED_HOURS)))).any():
                continue
            if sid not in bio.index or not np.isfinite(bio.loc[sid, "bmi"]):
                continue
            for dev in ("dexcom", "libre"):
                sub = cgm[(cgm.subject == sid) & (cgm.device == dev)]
                if sub.empty:
                    continue
                ts, gl = sub["timestamp"].to_numpy(), sub["glucose_mgdl"].to_numpy()
                ctx = (ts >= np.datetime64(t - pd.Timedelta(hours=CTX_HOURS))) & (ts <= np.datetime64(t))
                if ctx.sum() < 2:
                    continue
                glucose, mask, start_idx, _ = align_to_grid(
                    pd.Series(ts[ctx]), gl[ctx], binning="nearest" if dev == "libre" else "floor")
                if mask.mean() < MIN_COVERAGE_FRAC * achievable_coverage(NATIVE[dev]):
                    continue
                pre_val = float(gl[ctx][-1])
                if (np.datetime64(t) - ts[ctx][-1]) / np.timedelta64(1, "m") > MAX_GAP_MIN[dev]:
                    continue
                post = (ts > np.datetime64(t)) & (ts <= np.datetime64(t + pd.Timedelta(hours=PRED_HOURS + .5)))
                offsets = np.arange(1, NSTEPS[dev] + 1) * NATIVE[dev]
                traj, ok = sample_native(ts[post], gl[post], np.datetime64(t), offsets, MAX_GAP_MIN[dev])
                if not ok:
                    continue
                pre_offsets = -np.arange(PREMEAL_MIN // NATIVE[dev], 0, -1) * NATIVE[dev]
                pre_traj, pre_ok = sample_native(ts[ctx], gl[ctx], np.datetime64(t), pre_offsets, MAX_GAP_MIN[dev])
                if not pre_ok:
                    continue
                recs.append(dict(subject=sid, device=dev, meal_time=t, glucose=glucose, mask=mask,
                                 start_idx=start_idx, premeal_glucose=pre_val, premeal_traj=pre_traj,
                                 delta=traj - pre_val, **{c: meal[c] for c in
                                                          ("carbs", "protein", "fat", "fiber", "calories")},
                                 **{c: float(bio.loc[sid, c]) for c in ("fasting_glucose", "bmi", "dm_status")}))
    df = pd.DataFrame(recs)
    both = df.groupby(["subject", "meal_time"]).device.nunique()
    paired = both[both == 2].index
    df["paired"] = pd.MultiIndex.from_frame(df[["subject", "meal_time"]]).isin(paired)
    print(f"{int(df.paired.sum() / 2)} meals usable on both sensors, {df[df.paired].subject.nunique()} subjects")
    np.savez_compressed(
        a.out / "ppgr_windows.npz",
        glucose=np.stack(df.glucose.to_numpy()), mask=np.stack(df["mask"].to_numpy()),
        start_idx=df.start_idx.to_numpy().astype(np.int64),
        delta=np.array([np.pad(d, (0, 24 - len(d)), constant_values=np.nan) for d in df.delta], np.float32),
        premeal_traj=np.array([np.pad(p, (0, 12 - len(p)), constant_values=np.nan) for p in df.premeal_traj],
                              np.float32),
        subject=df.subject.to_numpy(), device=df.device.to_numpy(), paired=df.paired.to_numpy(),
        **{c: df[c].to_numpy(dtype=np.float32) for c in ("premeal_glucose", "carbs", "protein", "fat", "fiber",
                                                         "calories", "fasting_glucose", "bmi", "dm_status")})
    print(f"wrote {a.out / 'ppgr_windows.npz'}")


if __name__ == "__main__":
    main()

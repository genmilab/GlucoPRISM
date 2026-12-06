"""Check that the released GlucoPRISM weights reproduce the reference embeddings.

Embeds the four downstream cohorts with `weights/glucoprism/` and compares a
statistical signature of the filtered readout (shape, moments, first column
means and row norms) against `data/reference_embeddings.json`. The tolerances
absorb last-bit differences between BLAS libraries and devices; any changed
tensor exceeds them.

    python verify_released.py
"""
from __future__ import annotations

import os as _os, sys as _sys
from pathlib import Path as _P
ROOT = _P(_os.environ.get("GLUCOPRISM_ROOT", _P(__file__).resolve().parents[2]))
for _p in (ROOT / "src" / "core", ROOT / "src" / "core" / "released_model"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import json
import warnings

import numpy as np

from cgmkit import encoders

warnings.filterwarnings("ignore")
REFERENCE = ROOT / "data" / "reference_embeddings.json"
COHORTS = ["cgmacros", "stanford", "hall", "shanghait2dm"]
TOL = {"mean": 1e-6, "std": 1e-6, "min": 1e-5, "max": 1e-5, "abs_sum": 1e-2}


def signature(a: np.ndarray) -> dict:
    a = a.astype(np.float64)
    return {"shape": list(a.shape), "mean": float(a.mean()), "std": float(a.std()),
            "min": float(a.min()), "max": float(a.max()), "abs_sum": float(np.abs(a).sum()),
            "col_mean_head": [float(v) for v in a.mean(0)[:8]],
            "row_norm_head": [float(v) for v in np.linalg.norm(a, axis=1)[:8]]}


def compare(ref: dict, got: dict) -> tuple[bool, str, float]:
    if list(ref["shape"]) != list(got["shape"]):
        return False, "shape", 0.0
    worst, where = 0.0, ""
    for key, tol in TOL.items():
        scale = max(1.0, abs(ref[key]))
        gap = abs(ref[key] - got[key])
        if gap / scale > worst:
            worst, where = gap / scale, key
        if gap > tol * scale:
            return False, key, gap
    for key in ("col_mean_head", "row_norm_head"):
        for r, g in zip(ref[key], got[key]):
            if abs(r - g) > 1e-5 * max(1.0, abs(r)):
                return False, key, abs(r - g)
    return True, where, worst


def main() -> int:
    reference = json.loads(REFERENCE.read_text())
    from cgmkit import release_weights
    seed = release_weights.default_seed("glucoprism")
    failures = []
    for cohort in COHORTS:
        ok, where, gap = compare(reference[f"glucoprism-s{seed}__{cohort}__zTzS"],
                                 signature(encoders.embed_cohort("glucoprism", cohort)["zTzS"]))
        print(f"{cohort:<14}{'ok' if ok else 'MISMATCH (' + where + ')':<20}largest relative gap {gap:.2e}")
        if not ok:
            failures.append(cohort)
    print("\nverified: the released weights reproduce the reference embeddings" if not failures
          else f"\n{len(failures)} of {len(COHORTS)} cohorts differ from the reference")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())

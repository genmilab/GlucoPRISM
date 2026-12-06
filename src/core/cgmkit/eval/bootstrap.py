"""Paired differences over seeds and transfer directions.

Differences are formed per (seed, direction). Intervals resample seeds and
directions jointly and independently, with replacement (10,000 replicates by
default), because the twelve directions share cohorts and are not independent.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

METRICS = ("auc", "pr", "ece", "brier")


def two_way_bootstrap(frame: pd.DataFrame, value: str, n_boot: int = 10_000,
                      seed: int = 0) -> tuple[float, float, float]:
    """(mean, 2.5th, 97.5th percentile) of `value` over a seed x direction grid."""
    grid = frame.pivot_table(index="seed", columns="direction", values=value).to_numpy()
    rng = np.random.default_rng(seed)
    n_seed, n_dir = grid.shape
    si = rng.integers(0, n_seed, size=(n_boot, n_seed))
    di = rng.integers(0, n_dir, size=(n_boot, n_dir))
    boots = np.array([grid[np.ix_(a, b)].mean() for a, b in zip(si, di)])
    return float(grid.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def target_groups(cohorts=("cgmacros", "stanford", "hall")) -> dict:
    """Direction groups used in the paper: by target cohort and leave-one-target-out."""
    groups = {"all_12": lambda d: d,
              "not_into_cgmacros_8": lambda d: d[d.tgt != "cgmacros"],
              "into_cgmacros_4": lambda d: d[d.tgt == "cgmacros"]}
    for c in cohorts:
        groups[f"only_target_{c}"] = (lambda h: lambda d: d[d.tgt == h])(c)
        groups[f"leave_out_target_{c}"] = (lambda h: lambda d: d[d.tgt != h])(c)
    return groups


def paired_differences(rows: pd.DataFrame, reference: str, methods: list[str],
                       metrics=METRICS, n_boot: int = 10_000) -> pd.DataFrame:
    """Each method minus `reference`, summarised per direction group.

    `rows` holds one line per (method, seed, src, tgt, task) with the metric
    columns. Methods without a matching reference row are skipped.
    """
    df = rows.copy()
    df["direction"] = df.src + "->" + df.tgt + "|" + df.task
    ref = df[df.method == reference].set_index(["seed", "direction"])
    out = []
    for method in methods:
        cur = df[df.method == method].set_index(["seed", "direction"])
        common = cur.index.intersection(ref.index)
        if not len(common):
            continue
        diff = (cur.loc[common, list(metrics)] - ref.loc[common, list(metrics)]).reset_index()
        diff["tgt"] = diff.direction.str.split("->").str[1].str.split("|").str[0]
        for name, select in target_groups().items():
            part = select(diff)
            record = {"method": method, "reference": reference, "group": name,
                      "n_directions": int(part.direction.nunique()), "n_seeds": int(part.seed.nunique()),
                      "wins": int((part.groupby("direction").auc.mean() > 0).sum())}
            for metric in metrics:
                mean, lo, hi = two_way_bootstrap(part, metric, n_boot)
                record.update({f"d_{metric}": mean, f"d_{metric}_lo": lo, f"d_{metric}_hi": hi})
            out.append(record)
    return pd.DataFrame(out)

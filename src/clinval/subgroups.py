"""Subgroup performance with uncertainty.

A single overall AUC hides the case that matters most: a model that works on
the majority and fails on a smaller stratum. Confidence intervals are
bootstrapped rather than analytic so the same code works for AUC, PPV and
sensitivity, and so that small strata visibly report wide intervals instead of
a falsely precise point estimate.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def bootstrap_auc_ci(
    y: np.ndarray, p: np.ndarray, n_boot: int = 400, seed: int = 17, alpha: float = 0.05
) -> tuple[float, float, float]:
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    if len(np.unique(y)) < 2:
        return (np.nan, np.nan, np.nan)
    rng = np.random.default_rng(seed)
    point = roc_auc_score(y, p)
    draws = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        draws.append(roc_auc_score(y[idx], p[idx]))
    if not draws:
        return (point, np.nan, np.nan)
    lo, hi = np.percentile(draws, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return (float(point), float(lo), float(hi))


def by_subgroup(
    frame: pd.DataFrame,
    y: np.ndarray,
    p: np.ndarray,
    subgroup_cols: tuple[str, ...],
    threshold: float,
    min_n: int = 50,
    seed: int = 17,
) -> pd.DataFrame:
    rows = []
    alert = np.asarray(p) >= threshold
    for col in subgroup_cols:
        values = frame[col]
        if pd.api.types.is_numeric_dtype(values) and values.nunique() > 6:
            values = pd.cut(values, [0, 45, 65, 80, 120], labels=["<45", "45-64", "65-79", "80+"])
        for level, idx in values.groupby(values, observed=True).groups.items():
            idx = np.asarray(idx)
            if len(idx) < min_n:
                continue
            auc, lo, hi = bootstrap_auc_ci(y[idx], np.asarray(p)[idx], seed=seed)
            tp = int((alert[idx] & (y[idx] == 1)).sum())
            fp = int((alert[idx] & (y[idx] == 0)).sum())
            fn = int((~alert[idx] & (y[idx] == 1)).sum())
            rows.append(
                {
                    "attribute": col,
                    "subgroup": str(level),
                    "n": len(idx),
                    "event_rate": round(float(y[idx].mean()), 4),
                    "auc": round(auc, 4) if auc == auc else None,
                    "auc_ci_low": round(lo, 4) if lo == lo else None,
                    "auc_ci_high": round(hi, 4) if hi == hi else None,
                    "ppv": round(tp / max(tp + fp, 1), 4),
                    "sensitivity": round(tp / max(tp + fn, 1), 4),
                }
            )
    return pd.DataFrame(rows)


def assess(
    frame: pd.DataFrame,
    y: np.ndarray,
    p: np.ndarray,
    subgroup_cols: tuple[str, ...],
    threshold: float,
    min_ratio: float,
    seed: int = 17,
) -> dict:
    table = by_subgroup(frame, y, p, subgroup_cols, threshold, seed=seed)
    if table.empty:
        return {
            "check": "subgroup_equity",
            "status": "SKIPPED",
            "detail": "no subgroup reached the minimum stratum size",
            "table": [],
        }
    overall = roc_auc_score(y, p)
    table["auc_ratio_vs_overall"] = (table["auc"] / overall).round(4)
    # Only flag when the whole confidence interval sits below the tolerance --
    # otherwise every small stratum fails on noise alone.
    failing = table[table["auc_ci_high"] < overall * min_ratio]
    return {
        "check": "subgroup_equity",
        "overall_auc": round(float(overall), 4),
        "min_ratio": min_ratio,
        "failing_subgroups": failing[["attribute", "subgroup", "n", "auc"]].to_dict("records"),
        "status": "PASS" if failing.empty else "FAIL",
        "detail": (
            "no stratum performs significantly worse than the cohort overall"
            if failing.empty
            else "performance is significantly worse in "
            f"{', '.join(failing['subgroup'].astype(str))} -- the model should not be "
            "deployed uniformly across these groups"
        ),
        "table": table.to_dict(orient="records"),
    }

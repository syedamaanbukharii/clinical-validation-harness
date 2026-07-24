"""Decision curve analysis (Vickers & Elkin, 2006).

Net benefit answers the question a clinician actually asks: at the risk
threshold above which I would act, does using this model leave me better off
than acting on everyone or on no one?

    NB(p_t) = TP/N - (FP/N) * (p_t / (1 - p_t))

A model can have an excellent AUC and still sit below "treat everyone" across
the entire plausible threshold range, in which case it should not be deployed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def net_benefit(y: np.ndarray, scores: np.ndarray, thresholds: np.ndarray) -> pd.DataFrame:
    y = np.asarray(y, dtype=int)
    scores = np.asarray(scores, dtype=float)
    n = len(y)
    prevalence = y.mean()

    rows = []
    for p_t in thresholds:
        act = scores >= p_t
        tp = int(((act) & (y == 1)).sum())
        fp = int(((act) & (y == 0)).sum())
        odds = p_t / (1 - p_t)
        rows.append(
            {
                "threshold": round(float(p_t), 4),
                "net_benefit_model": tp / n - (fp / n) * odds,
                "net_benefit_treat_all": prevalence - (1 - prevalence) * odds,
                "net_benefit_treat_none": 0.0,
            }
        )
    df = pd.DataFrame(rows)
    df["advantage_over_best_default"] = df["net_benefit_model"] - df[
        ["net_benefit_treat_all", "net_benefit_treat_none"]
    ].max(axis=1)
    return df


def summarise(
    y: np.ndarray, scores: np.ndarray, lo: float = 0.05, hi: float = 0.40, n: int = 36
) -> dict:
    """Summarise over the clinically plausible threshold range."""
    curve = net_benefit(y, scores, np.linspace(lo, hi, n))
    beats = curve["advantage_over_best_default"] > 0
    return {
        "check": "net_benefit",
        "threshold_range": [lo, hi],
        "share_of_range_beating_defaults": round(float(beats.mean()), 4),
        "max_advantage": round(float(curve["advantage_over_best_default"].max()), 5),
        "status": "PASS" if beats.mean() > 0.5 else "FAIL",
        "detail": (
            "the model adds net benefit over treating everyone / no one across most of "
            "the plausible threshold range"
            if beats.mean() > 0.5
            else "over most of the plausible threshold range the model is no better than "
            "a blanket policy -- clinical value is not established"
        ),
        "curve": curve.round(5).to_dict(orient="records"),
    }

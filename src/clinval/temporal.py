"""Temporal validation.

Clinical models decay because practice changes: coding, staffing, guidelines,
case mix. A model validated only on a random split has never been asked whether
it survives next quarter. This splits the cohort chronologically and reports
performance period by period.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def by_period(
    frame: pd.DataFrame, y: np.ndarray, p: np.ndarray, time_col: str, freq: str = "QE"
) -> pd.DataFrame:
    df = pd.DataFrame(
        {"t": pd.to_datetime(frame[time_col]), "y": np.asarray(y, dtype=int), "p": np.asarray(p)}
    )
    df["period"] = df["t"].dt.to_period(freq.rstrip("E")).astype(str)
    rows = []
    for period, part in df.groupby("period"):
        if len(part) < 50 or part["y"].nunique() < 2:
            continue
        rows.append(
            {
                "period": period,
                "n": len(part),
                "event_rate": round(float(part["y"].mean()), 4),
                "auc": round(float(roc_auc_score(part["y"], part["p"])), 4),
                "mean_predicted_risk": round(float(part["p"].mean()), 4),
            }
        )
    return pd.DataFrame(rows)


def assess(
    frame: pd.DataFrame,
    y: np.ndarray,
    p: np.ndarray,
    time_col: str,
    max_drop: float,
    freq: str = "QE",
) -> dict:
    table = by_period(frame, y, p, time_col, freq)
    if len(table) < 2:
        return {
            "check": "temporal_stability",
            "status": "SKIPPED",
            "detail": "cohort does not span enough periods to assess drift",
            "table": table.to_dict("records"),
        }
    drop = float(table["auc"].iloc[0] - table["auc"].iloc[-1])
    spread = float(table["auc"].max() - table["auc"].min())
    ok = drop <= max_drop
    return {
        "check": "temporal_stability",
        "first_period_auc": float(table["auc"].iloc[0]),
        "last_period_auc": float(table["auc"].iloc[-1]),
        "auc_drop": round(drop, 4),
        "auc_spread_across_periods": round(spread, 4),
        "status": "PASS" if ok else "FAIL",
        "detail": (
            "discrimination is stable across the observation period"
            if ok
            else f"AUC fell {drop:.3f} from the first to the last period -- the model is "
            "drifting and needs a monitoring and refresh plan before deployment"
        ),
        "table": table.to_dict("records"),
    }

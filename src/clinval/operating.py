"""Deployment-realistic performance.

A ward can absorb a fixed number of alerts per day. Everything that matters
follows from that budget: the threshold, the positive predictive value, the
number of charts a nurse must review per true case (NNE), and how much warning
the alert actually buys. AUC is invariant to all of it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def threshold_for_alert_budget(scores: np.ndarray, alerts_per_100: float) -> float:
    """Highest-risk k% of encounters alert; returns the score cut-off."""
    share = np.clip(alerts_per_100 / 100.0, 1e-6, 1.0)
    return float(np.quantile(scores, 1 - share))


def operating_point(
    y: np.ndarray, scores: np.ndarray, lead_times: np.ndarray, alerts_per_100: float
) -> dict:
    y = np.asarray(y, dtype=int)
    scores = np.asarray(scores, dtype=float)
    threshold = threshold_for_alert_budget(scores, alerts_per_100)
    alert = scores >= threshold

    tp = int(((alert == 1) & (y == 1)).sum())
    fp = int(((alert == 1) & (y == 0)).sum())
    fn = int(((alert == 0) & (y == 1)).sum())

    ppv = tp / max(tp + fp, 1)
    sensitivity = tp / max(tp + fn, 1)

    # Lead time is only meaningful for events the model actually caught.
    event_alert = alert[y == 1]
    caught_leads = lead_times[event_alert] if len(lead_times) == int((y == 1).sum()) else lead_times

    return {
        "alerts_per_100_encounters": alerts_per_100,
        "score_threshold": round(threshold, 6),
        "alert_rate": round(float(alert.mean()), 4),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "ppv": round(ppv, 4),
        "sensitivity": round(sensitivity, 4),
        "number_needed_to_evaluate": round(1 / ppv, 1) if ppv else None,
        "median_lead_time_hours": round(float(np.median(caught_leads)), 2)
        if len(caught_leads)
        else None,
        "iqr_lead_time_hours": [
            round(float(np.percentile(caught_leads, 25)), 2),
            round(float(np.percentile(caught_leads, 75)), 2),
        ]
        if len(caught_leads)
        else None,
        "share_alerts_under_1h_warning": round(float(np.mean(caught_leads < 1)), 4)
        if len(caught_leads)
        else None,
    }


def budget_sweep(
    y: np.ndarray, scores: np.ndarray, lead_times: np.ndarray, budgets=(2, 5, 10, 20, 50)
) -> pd.DataFrame:
    """What the ward gets for each alert budget it is willing to fund."""
    return pd.DataFrame([operating_point(y, scores, lead_times, b) for b in budgets])

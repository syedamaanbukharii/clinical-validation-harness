"""Calibration.

A discriminating model that is badly calibrated cannot be used for a risk
threshold, and a risk threshold is how every clinical model is deployed.
Reported as Cox calibration intercept and slope -- the form the clinical
prediction literature (TRIPOD) expects -- plus expected calibration error.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression


def _logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), eps, 1 - eps)
    return np.log(p / (1 - p))


def cox_calibration(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    """Slope: regress y on logit(p). Intercept: fit `a` in sigmoid(a + logit(p)).

    slope < 1 means the predictions are too extreme (the usual overfitting
    signature); intercept != 0 means the average risk level is off. The
    intercept is a genuine offset model -- sklearn has no offset term, so it is
    fitted directly by maximising the Bernoulli likelihood in one dimension.
    """
    y = np.asarray(y, dtype=int)
    lp = _logit(p)
    slope_model = LogisticRegression(C=1e9, max_iter=1000).fit(lp.reshape(-1, 1), y)
    slope = float(slope_model.coef_[0][0])

    def negative_log_likelihood(a: float) -> float:
        z = a + lp
        return float(np.sum(np.logaddexp(0, z) - y * z))

    fit = minimize_scalar(negative_log_likelihood, bounds=(-10, 10), method="bounded")
    intercept = float(fit.x)
    return intercept, slope


def expected_calibration_error(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    df = pd.DataFrame({"y": np.asarray(y, dtype=int), "p": np.asarray(p, dtype=float)})
    df["bin"] = pd.qcut(df["p"], n_bins, labels=False, duplicates="drop")
    grouped = df.groupby("bin").agg(n=("y", "size"), obs=("y", "mean"), exp=("p", "mean"))
    return float((grouped["n"] / len(df) * (grouped["obs"] - grouped["exp"]).abs()).sum())


def calibration_table(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    df = pd.DataFrame({"y": np.asarray(y, dtype=int), "p": np.asarray(p, dtype=float)})
    df["bin"] = pd.qcut(df["p"], n_bins, labels=False, duplicates="drop")
    out = (
        df.groupby("bin")
        .agg(n=("y", "size"), predicted=("p", "mean"), observed=("y", "mean"))
        .reset_index()
    )
    out["gap"] = (out["observed"] - out["predicted"]).round(4)
    return out.round(4)


def assess(y: np.ndarray, p: np.ndarray, max_slope_error: float, max_ece: float) -> dict:
    intercept, slope = cox_calibration(y, p)
    ece = expected_calibration_error(y, p)
    ok = abs(slope - 1) <= max_slope_error and ece <= max_ece
    return {
        "check": "calibration",
        "calibration_slope": round(slope, 4),
        "calibration_intercept": round(intercept, 4),
        "expected_calibration_error": round(ece, 4),
        "status": "PASS" if ok else "FAIL",
        "detail": (
            "predicted risks match observed risks closely enough to support a "
            "threshold-based policy"
            if ok
            else f"slope {slope:.2f} (want 1.00 +/- {max_slope_error}), ECE {ece:.3f}: "
            "predicted risks cannot be read as probabilities without recalibration"
        ),
        "table": calibration_table(y, p).to_dict(orient="records"),
    }

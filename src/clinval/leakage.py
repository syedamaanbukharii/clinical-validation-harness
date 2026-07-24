"""Leakage detection.

Three failure modes account for most clinical models that validate beautifully
and then fail on the ward:

1. Patient overlap  -- the same person in train and test. Row-level splitting
   causes it silently and can add 0.05-0.15 AUC.
2. Treatment leakage -- a feature that is a *consequence* of clinicians already
   suspecting the outcome (antibiotics ordered, ICU transfer, a lactate being
   drawn at all). The model learns to predict the clinician, not the disease,
   and adds nothing at the moment a decision is actually needed.
3. Temporal leakage -- a feature measured after the prediction timestamp.

None of these are visible in an AUC. All three are mechanically detectable.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def patient_overlap(train_patients: set, test_patients: set, total_patients: int) -> dict:
    shared = train_patients & test_patients
    return {
        "check": "patient_overlap",
        "n_shared_patients": len(shared),
        "share_of_test_contaminated": round(len(shared) / max(len(test_patients), 1), 4),
        "status": "FAIL" if shared else "PASS",
        "detail": (
            f"{len(shared)} patients appear in both train and test; split by "
            f"{'patient' if shared else 'patient (correct)'}"
        ),
    }


def single_feature_auc(X: pd.DataFrame, y: np.ndarray) -> pd.Series:
    """AUC of each feature used alone. A lone feature above ~0.80 in a clinical
    problem is nearly always an artefact of care, not physiology."""
    scores = {}
    for col in X.columns:
        v = pd.to_numeric(X[col], errors="coerce")
        mask = v.notna()
        if mask.sum() < 30 or len(np.unique(y[mask])) < 2 or v[mask].nunique() < 2:
            continue
        auc = roc_auc_score(y[mask], v[mask])
        scores[col] = max(auc, 1 - auc)
    return pd.Series(scores).sort_values(ascending=False)


def suspicious_features(X: pd.DataFrame, y: np.ndarray, threshold: float = 0.80) -> dict:
    aucs = single_feature_auc(X, y)
    flagged = aucs[aucs >= threshold]
    return {
        "check": "single_feature_dominance",
        "threshold": threshold,
        "flagged": {k: round(float(v), 4) for k, v in flagged.items()},
        "top_five": {k: round(float(v), 4) for k, v in aucs.head(5).items()},
        "status": "FAIL" if len(flagged) else "PASS",
        "detail": (
            "no single feature dominates"
            if not len(flagged)
            else f"{list(flagged.index)} each separate the outcome almost alone -- "
            "verify they are not recorded as a result of the outcome being suspected"
        ),
    }


def informative_missingness(X: pd.DataFrame, y: np.ndarray, max_gap: float = 0.15) -> dict:
    """Whether a measurement *exists* should not predict the outcome.

    When it does -- lactate drawn in 80% of septic patients and 15% of others --
    the model is learning the ordering behaviour of the treating team. In
    production, at the moment of prediction, that test has not been ordered yet.
    """
    rows = []
    for col in X.columns:
        missing = X[col].isna()
        if not missing.any():
            continue
        rate_pos = float(missing[y == 1].mean())
        rate_neg = float(missing[y == 0].mean())
        rows.append(
            {
                "feature": col,
                "missing_if_event": round(rate_pos, 4),
                "missing_if_no_event": round(rate_neg, 4),
                "gap": round(abs(rate_pos - rate_neg), 4),
            }
        )
    table = pd.DataFrame(rows).sort_values("gap", ascending=False) if rows else pd.DataFrame()
    flagged = table[table["gap"] > max_gap]["feature"].tolist() if len(table) else []
    return {
        "check": "informative_missingness",
        "max_gap": max_gap,
        "flagged": flagged,
        "table": table.to_dict(orient="records") if len(table) else [],
        "status": "FAIL" if flagged else "PASS",
        "detail": (
            "missingness is unrelated to the outcome"
            if not flagged
            else f"{flagged}: whether the test was ordered predicts the outcome, so the "
            "model may be learning clinician suspicion rather than physiology"
        ),
    }


def temporal_leakage(
    frame: pd.DataFrame, prediction_time_col: str, feature_time_cols: dict[str, str]
) -> dict:
    """Any feature whose measurement timestamp is after the prediction time."""
    offenders = {}
    for feature, time_col in feature_time_cols.items():
        if time_col not in frame.columns:
            continue
        late = pd.to_datetime(frame[time_col]) > pd.to_datetime(frame[prediction_time_col])
        if late.any():
            offenders[feature] = round(float(late.mean()), 4)
    return {
        "check": "temporal_leakage",
        "flagged": offenders,
        "status": "FAIL" if offenders else "PASS",
        "detail": (
            "all feature timestamps precede the prediction time"
            if not offenders
            else f"{list(offenders)} are measured after the prediction moment and "
            "would not exist in production"
        ),
    }


def run_all(
    X: pd.DataFrame,
    y: np.ndarray,
    train_patients: set | None = None,
    test_patients: set | None = None,
    total_patients: int = 0,
    frame: pd.DataFrame | None = None,
    prediction_time_col: str | None = None,
    feature_time_cols: dict[str, str] | None = None,
) -> list[dict]:
    checks = [suspicious_features(X, y), informative_missingness(X, y)]
    if train_patients is not None and test_patients is not None:
        checks.insert(0, patient_overlap(train_patients, test_patients, total_patients))
    if frame is not None and prediction_time_col and feature_time_cols:
        checks.append(temporal_leakage(frame, prediction_time_col, feature_time_cols))
    return checks

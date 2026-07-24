"""A cohort simulator whose flaws can be switched on and off.

Why simulation here, when it would be indefensible for reporting model
performance: this package is a *detector*, and a detector is validated by
feeding it inputs whose ground truth you control. Every flag below plants a
specific, named defect, and the test suite asserts that the corresponding check
fires. That is an argument synthetic data can actually support.

Nothing in this module should ever be used to make a claim about how well a
sepsis model works. For that, point ``load_cohort_csv`` at MIMIC-IV, eICU or
your own warehouse extract.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .cohort import Cohort

FEATURES = [
    "age",
    "comorbidity_count",
    "heart_rate_max",
    "resp_rate_max",
    "temp_max",
    "sbp_min",
    "spo2_min",
    "wbc",
    "creatinine",
    "lactate",
]
LEAKY_FEATURE = "antibiotics_ordered"


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


def simulate_cohort(
    n_patients: int = 6_000,
    seed: int = 17,
    assessment_hour: float = 6.0,
    event_rate: float = 0.09,
    include_treatment_feature: bool = False,
    informative_lactate_missingness: bool = True,
    drift_auc_per_year: float = 0.0,
    months: int = 24,
) -> Cohort:
    """Simulate an inpatient early-warning cohort.

    assessment_hour                when the prediction is made, hours after
                                   admission. Pushing it later shortens the
                                   warning time without changing the AUC -- the
                                   flaw that makes a model useless in practice.
    include_treatment_feature      adds `antibiotics_ordered`, which is caused by
                                   clinician suspicion rather than causing the
                                   outcome.
    informative_lactate_missingness  lactate gets drawn mainly when the team is
                                   already worried, so its presence leaks.
    drift_auc_per_year             degrades the signal over calendar time.
    """
    rng = np.random.default_rng(seed)

    # Some patients are admitted more than once. This is what makes row-level
    # splitting dangerous, and it is true of every real hospital extract.
    n_encounters = int(n_patients * 1.8)
    patient_ids = np.concatenate(
        [np.arange(n_patients), rng.integers(0, n_patients, n_encounters - n_patients)]
    )
    rng.shuffle(patient_ids)
    n = len(patient_ids)

    admission = pd.Timestamp("2023-01-01") + pd.to_timedelta(
        rng.integers(0, months * 30 * 24, n), unit="h"
    )
    prediction_time = admission + pd.to_timedelta(assessment_hour, unit="h")

    # Patient-level frailty, so repeat encounters of the same patient correlate.
    frailty = rng.normal(0, 0.8, n_patients)[patient_ids]
    age = np.clip(rng.normal(64, 17, n), 18, 98).round().astype(int)
    sex = rng.choice(["female", "male"], n, p=[0.49, 0.51])
    comorbidity = rng.poisson(1.6, n) + (age > 70).astype(int)

    severity = 0.9 * frailty + 0.35 * (age - 64) / 17 + 0.25 * comorbidity + rng.normal(0, 1.0, n)

    # Deterioration onset, in hours after admission. Not everyone deteriorates.
    logit_event = -2.4 + 1.15 * severity
    logit_event += np.log(event_rate / (1 - event_rate)) - np.log(
        _sigmoid(logit_event).mean() / (1 - _sigmoid(logit_event).mean())
    )
    will_deteriorate = rng.binomial(1, _sigmoid(logit_event)).astype(bool)
    onset_hour = rng.lognormal(mean=np.log(20), sigma=0.28, size=n)

    # Only encounters still event-free at the assessment moment enter the cohort.
    eligible = ~will_deteriorate | (onset_hour > assessment_hour)
    label = (will_deteriorate & (onset_hour > assessment_hour)).astype(int)
    event_time = pd.Series(pd.NaT, index=range(n))
    event_time[label == 1] = (admission + pd.to_timedelta(onset_hour, unit="h"))[label == 1]

    # Physiology at the assessment moment: worse with severity, and worse the
    # closer the assessment sits to onset.
    proximity = np.where(label == 1, np.clip(1 - (onset_hour - assessment_hour) / 36, 0, 1), 0)
    calendar_years = (prediction_time - prediction_time.min()).total_seconds() / (3600 * 24 * 365)
    decay = 1 - drift_auc_per_year * calendar_years

    acute = (0.34 * severity + 0.85 * proximity) * decay
    heart_rate = np.clip(rng.normal(86, 14, n) + 6.5 * acute, 40, 190)
    resp_rate = np.clip(rng.normal(18, 3.5, n) + 1.9 * acute, 8, 55)
    temp = np.clip(rng.normal(36.9, 0.6, n) + 0.28 * acute, 33.5, 41.5)
    sbp = np.clip(rng.normal(126, 18, n) - 7.5 * acute, 60, 210)
    spo2 = np.clip(rng.normal(96.5, 2.2, n) - 1.2 * acute, 70, 100)
    wbc = np.clip(rng.lognormal(np.log(8.4), 0.35, n) + 1.1 * acute, 0.5, 60)
    creatinine = np.clip(rng.lognormal(np.log(0.95), 0.45, n) + 0.13 * acute, 0.2, 12)

    lactate_value = np.clip(rng.lognormal(np.log(1.4), 0.45, n) + 0.33 * acute, 0.2, 15)
    if informative_lactate_missingness:
        # Drawn mostly when the team is already suspicious.
        drawn = rng.binomial(1, _sigmoid(-1.4 + 1.9 * acute)).astype(bool)
    else:
        drawn = rng.binomial(1, 0.42, n).astype(bool)
    lactate = np.where(drawn, lactate_value, np.nan)

    frame = pd.DataFrame(
        {
            "encounter_id": [f"ENC{i:07d}" for i in range(n)],
            "patient_id": [f"PT{p:06d}" for p in patient_ids],
            "prediction_time": prediction_time,
            "event_time": event_time.to_numpy(),
            "label": label,
            "age": age,
            "sex": sex,
            "comorbidity_count": comorbidity,
            "heart_rate_max": heart_rate.round(1),
            "resp_rate_max": resp_rate.round(1),
            "temp_max": temp.round(2),
            "sbp_min": sbp.round(1),
            "spo2_min": spo2.round(1),
            "wbc": wbc.round(2),
            "creatinine": creatinine.round(2),
            "lactate": np.round(lactate, 2),
        }
    )

    features = list(FEATURES)
    if include_treatment_feature:
        # Ordered because a clinician already suspected deterioration. Available
        # in the retrospective extract; not available at the decision moment.
        suspicion = _sigmoid(-2.2 + 2.6 * acute + 1.1 * label)
        frame[LEAKY_FEATURE] = rng.binomial(1, suspicion)
        frame["antibiotics_time"] = frame["prediction_time"] + pd.to_timedelta(
            rng.integers(-2, 10, n), unit="h"
        )
        features.append(LEAKY_FEATURE)

    frame = frame[eligible].reset_index(drop=True)

    return Cohort(
        frame=frame,
        feature_cols=features,
        subgroup_cols=("age", "sex"),
    )


def load_cohort_csv(path, feature_cols: list[str], subgroup_cols: tuple[str, ...] = ()) -> Cohort:
    """Load a real extract. Expected columns: encounter_id, patient_id,
    prediction_time, event_time, label, plus the features.

    The file is read from PHI_DATA_DIR and never copied into the repository --
    `data/` is git-ignored in full.
    """
    frame = pd.read_csv(path, parse_dates=["prediction_time", "event_time"])
    return Cohort(frame=frame, feature_cols=feature_cols, subgroup_cols=subgroup_cols)

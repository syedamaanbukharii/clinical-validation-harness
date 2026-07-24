"""The cohort contract.

Every check in this package needs the same five things, and refusing to run
without them is the point: most published clinical models cannot be validated
because the timestamps were never kept.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

ID_LIKE = ("mrn", "patient_name", "ssn", "address", "phone", "dob", "note", "free_text")

# Unlike lending, where ECOA prohibits age and sex outright, age and sex are
# legitimate physiological inputs to a clinical model. The prohibited category
# here is different, and narrower.
RACE_LIKE = ("race", "ethnicity")


class CohortError(ValueError):
    pass


@dataclass
class Cohort:
    """A validated prediction cohort.

    frame            one row per encounter
    patient_col      groups encounters belonging to the same person
    encounter_col    unique row key
    time_col         the moment the prediction would be made in production
    label_col        the binary outcome
    event_time_col   when the outcome occurred (NaT for non-events) -- required
                     for lead-time analysis, which is what separates a useful
                     early-warning model from an expensive one
    feature_cols     the model inputs
    subgroup_cols    strata for the equity analysis. These MAY also be model
                     inputs -- age and sex carry real physiological signal --
                     but the overlap is recorded in the report so a reviewer
                     can see it
    """

    frame: pd.DataFrame
    feature_cols: list[str]
    label_col: str = "label"
    patient_col: str = "patient_id"
    encounter_col: str = "encounter_id"
    time_col: str = "prediction_time"
    event_time_col: str = "event_time"
    subgroup_cols: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        required = [
            self.label_col,
            self.patient_col,
            self.encounter_col,
            self.time_col,
            self.event_time_col,
            *self.feature_cols,
        ]
        missing = [c for c in required if c not in self.frame.columns]
        if missing:
            raise CohortError(f"cohort is missing required columns: {missing}")

        if self.frame[self.encounter_col].duplicated().any():
            raise CohortError("encounter_col must be unique -- one row per encounter")

        labels = set(pd.unique(self.frame[self.label_col].dropna()))
        if not labels <= {0, 1}:
            raise CohortError(f"{self.label_col} must be binary, found {sorted(labels)[:5]}")

        leaked = [c for c in self.feature_cols if any(token in c.lower() for token in ID_LIKE)]
        if leaked:
            raise CohortError(
                f"identifier-like columns must never be features (PHI risk): {leaked}"
            )

        overlap = sorted(set(self.feature_cols) & set(self.subgroup_cols))
        self.subgroups_used_as_inputs = overlap

        prohibited = [c for c in self.feature_cols if any(t in c.lower() for t in RACE_LIKE)]
        if prohibited:
            raise CohortError(
                f"race and ethnicity must not be model inputs: {prohibited}. Race-corrected "
                "clinical algorithms (eGFR, spirometry, VBAC) encoded disparities as biology "
                "and have been retired; if a clinical justification exists it belongs in a "
                "documented exception, not a feature list."
            )

        for col in (self.time_col, self.event_time_col):
            self.frame[col] = pd.to_datetime(self.frame[col])

    # ------------------------------------------------------------------ views
    @property
    def y(self) -> np.ndarray:
        return self.frame[self.label_col].to_numpy(dtype=int)

    @property
    def X(self) -> pd.DataFrame:
        return self.frame[self.feature_cols]

    @property
    def n_patients(self) -> int:
        return int(self.frame[self.patient_col].nunique())

    def lead_times_hours(self) -> np.ndarray:
        """Hours between the prediction and the event, for events only."""
        events = self.frame[self.frame[self.label_col] == 1]
        delta = events[self.event_time_col] - events[self.time_col]
        return (delta.dt.total_seconds() / 3600).to_numpy(dtype=float)

    def split_by_patient(self, test_size: float = 0.3, seed: int = 17):
        """Patient-level split. Row-level splitting puts the same person on both
        sides and is the single most common source of inflated clinical AUCs."""
        rng = np.random.default_rng(seed)
        patients = self.frame[self.patient_col].unique()
        patients = patients[rng.permutation(len(patients))]
        cut = int(len(patients) * (1 - test_size))
        train_ids, test_ids = set(patients[:cut]), set(patients[cut:])
        mask = self.frame[self.patient_col].isin(train_ids)
        return (
            self._subset(mask),
            self._subset(self.frame[self.patient_col].isin(test_ids)),
            (
                train_ids,
                test_ids,
            ),
        )

    def split_by_time(self, cutoff: pd.Timestamp):
        return self._subset(self.frame[self.time_col] <= cutoff), self._subset(
            self.frame[self.time_col] > cutoff
        )

    def _subset(self, mask) -> Cohort:
        return Cohort(
            frame=self.frame[mask].reset_index(drop=True),
            feature_cols=self.feature_cols,
            label_col=self.label_col,
            patient_col=self.patient_col,
            encounter_col=self.encounter_col,
            time_col=self.time_col,
            event_time_col=self.event_time_col,
            subgroup_cols=self.subgroup_cols,
        )

    def summary(self) -> dict:
        lead = self.lead_times_hours()
        return {
            "encounters": int(len(self.frame)),
            "patients": self.n_patients,
            "encounters_per_patient": round(len(self.frame) / max(self.n_patients, 1), 2),
            "event_rate": round(float(self.frame[self.label_col].mean()), 4),
            "median_lead_time_hours": round(float(np.median(lead)), 2) if len(lead) else None,
            "period": [
                str(self.frame[self.time_col].min().date()),
                str(self.frame[self.time_col].max().date()),
            ],
        }

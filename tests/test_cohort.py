import pandas as pd
import pytest

from clinval.cohort import Cohort, CohortError


def _frame(n=200):
    return pd.DataFrame(
        {
            "encounter_id": [f"E{i}" for i in range(n)],
            "patient_id": [f"P{i // 2}" for i in range(n)],
            "prediction_time": pd.date_range("2023-01-01", periods=n, freq="h"),
            "event_time": pd.NaT,
            "label": [i % 5 == 0 for i in range(n)],
            "hr": range(n),
            "age": [40 + i % 50 for i in range(n)],
        }
    )


def test_identifier_columns_cannot_be_features():
    frame = _frame().assign(patient_name="x")
    with pytest.raises(CohortError, match="PHI"):
        Cohort(frame=frame, feature_cols=["hr", "patient_name"])


def test_race_cannot_be_a_model_input():
    frame = _frame().assign(race="x")
    with pytest.raises(CohortError, match="race and ethnicity"):
        Cohort(frame=frame, feature_cols=["hr", "race"])


def test_age_may_be_both_a_feature_and_a_subgroup():
    """Unlike lending, age carries real physiological signal in medicine."""
    cohort = Cohort(frame=_frame(), feature_cols=["hr", "age"], subgroup_cols=("age",))
    assert cohort.subgroups_used_as_inputs == ["age"]


def test_duplicate_encounters_rejected():
    frame = _frame()
    frame.loc[1, "encounter_id"] = frame.loc[0, "encounter_id"]
    with pytest.raises(CohortError, match="unique"):
        Cohort(frame=frame, feature_cols=["hr"])


def test_missing_event_time_column_rejected():
    with pytest.raises(CohortError, match="missing required columns"):
        Cohort(frame=_frame().drop(columns=["event_time"]), feature_cols=["hr"])


def test_patient_split_never_shares_a_patient(clean_cohort):
    train, test, (train_ids, test_ids) = clean_cohort.split_by_patient(seed=1)
    assert not train_ids & test_ids
    assert len(train.frame) + len(test.frame) == len(clean_cohort.frame)

"""Each planted defect must be caught by its corresponding check."""

import numpy as np

from clinval import leakage
from clinval.simulate import simulate_cohort

SEED = 17


def test_patient_overlap_is_caught():
    result = leakage.patient_overlap({"a", "b"}, {"b", "c"}, 3)
    assert result["status"] == "FAIL"
    assert result["n_shared_patients"] == 1


def test_clean_split_passes():
    assert leakage.patient_overlap({"a"}, {"b"}, 2)["status"] == "PASS"


def test_treatment_feature_is_flagged_as_dominant():
    cohort = simulate_cohort(n_patients=3000, seed=SEED, include_treatment_feature=True)
    result = leakage.suspicious_features(cohort.X, cohort.y, threshold=0.70)
    assert "antibiotics_ordered" in result["flagged"]
    assert result["status"] == "FAIL"


def test_clean_features_are_not_flagged():
    cohort = simulate_cohort(n_patients=3000, seed=SEED, informative_lactate_missingness=False)
    assert leakage.suspicious_features(cohort.X, cohort.y)["status"] == "PASS"


def test_informative_missingness_is_caught_when_planted():
    cohort = simulate_cohort(n_patients=3000, seed=SEED, informative_lactate_missingness=True)
    result = leakage.informative_missingness(cohort.X, cohort.y)
    assert "lactate" in result["flagged"]


def test_informative_missingness_passes_when_missing_at_random():
    cohort = simulate_cohort(n_patients=3000, seed=SEED, informative_lactate_missingness=False)
    assert leakage.informative_missingness(cohort.X, cohort.y)["status"] == "PASS"


def test_temporal_leakage_is_caught():
    cohort = simulate_cohort(n_patients=1500, seed=SEED, include_treatment_feature=True)
    result = leakage.temporal_leakage(
        cohort.frame, "prediction_time", {"antibiotics_ordered": "antibiotics_time"}
    )
    assert result["status"] == "FAIL"
    assert result["flagged"]["antibiotics_ordered"] > 0


def test_single_feature_auc_is_direction_agnostic():
    """sbp_min falls as risk rises; the check must not miss it for being inverse."""
    cohort = simulate_cohort(n_patients=2000, seed=SEED)
    aucs = leakage.single_feature_auc(cohort.X, cohort.y)
    assert aucs["sbp_min"] > 0.5
    assert np.all(aucs >= 0.5)

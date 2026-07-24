"""The harness must reach the right verdict on each planted defect, and must
not reach it for the wrong reason."""

import numpy as np
from conftest import SEED, numeric
from sklearn.ensemble import HistGradientBoostingClassifier

from clinval.config import Gates
from clinval.harness import validate
from clinval.simulate import simulate_cohort


def _verdict(cohort, **kwargs):
    train, test, (tr, te) = cohort.split_by_patient(seed=SEED)
    model = HistGradientBoostingClassifier(
        max_depth=4, learning_rate=0.07, max_iter=200, random_state=SEED
    ).fit(numeric(train.X), train.y)
    preds = model.predict_proba(numeric(test.X))[:, 1]
    return validate(test, preds, Gates(**kwargs), train_patients=tr, test_patients=te, seed=SEED)


def test_clean_model_has_no_leakage_blockers(fitted):
    test, preds, (tr, te) = fitted
    result = validate(
        test, preds, Gates(alerts_per_100_encounters=20), train_patients=tr, test_patients=te
    )
    leakage_checks = {"patient_overlap", "single_feature_dominance", "informative_missingness"}
    assert not leakage_checks & set(result.blockers)


def test_treatment_leakage_produces_no_go():
    cohort = simulate_cohort(n_patients=3000, seed=SEED, include_treatment_feature=True)
    result = _verdict(cohort)
    assert result.verdict == "NO-GO"
    assert "single_feature_dominance" in result.blockers


def test_row_level_split_is_blocked_even_though_auc_looks_fine():
    """The whole point: the metric does not reveal this, the structural check does."""
    cohort = simulate_cohort(n_patients=3000, seed=SEED, informative_lactate_missingness=False)
    rng = np.random.default_rng(SEED)
    mask = rng.random(len(cohort.frame)) < 0.7
    train, test = cohort._subset(mask), cohort._subset(~mask)
    model = HistGradientBoostingClassifier(
        max_depth=4, learning_rate=0.07, max_iter=200, random_state=SEED
    ).fit(numeric(train.X), train.y)
    preds = model.predict_proba(numeric(test.X))[:, 1]
    result = validate(
        test,
        preds,
        Gates(alerts_per_100_encounters=20),
        train_patients=set(train.frame.patient_id),
        test_patients=set(test.frame.patient_id),
    )
    assert "patient_overlap" in result.blockers
    assert result.headline["auc"] > 0.65  # the AUC gives no warning at all


def test_short_warning_time_is_blocked_despite_a_higher_auc():
    late = simulate_cohort(
        n_patients=3000, seed=SEED, assessment_hour=22, informative_lactate_missingness=False
    )
    result = _verdict(late)
    assert result.verdict == "NO-GO"
    assert "operating_point" in result.blockers
    assert "warning" in _detail(result, "operating_point")


def test_alert_budget_changes_the_verdict_not_the_model(fitted):
    test, preds, (tr, te) = fitted
    tight = validate(
        test, preds, Gates(alerts_per_100_encounters=5), train_patients=tr, test_patients=te
    )
    loose = validate(
        test, preds, Gates(alerts_per_100_encounters=30), train_patients=tr, test_patients=te
    )
    # Identical model, identical AUC, opposite verdicts. What changed is how much
    # chart review the ward is willing to fund.
    assert tight.headline["auc"] == loose.headline["auc"]
    assert tight.verdict == "NO-GO"
    assert loose.verdict != "NO-GO"
    assert loose.headline["sensitivity_at_budget"] > tight.headline["sensitivity_at_budget"]


def test_prediction_length_mismatch_is_rejected(fitted):
    test, preds, _ = fitted
    try:
        validate(test, preds[:-5], Gates())
    except ValueError as exc:
        assert "predictions" in str(exc)
    else:
        raise AssertionError("expected a ValueError")


def _detail(result, name):
    return next(c["detail"] for c in result.checks if c["check"] == name)

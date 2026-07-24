import numpy as np

from clinval import calibration, netbenefit, operating, subgroups


def _synthetic(n=4000, seed=3, noise=0.0):
    rng = np.random.default_rng(seed)
    p_true = rng.beta(2, 12, n)
    y = rng.binomial(1, p_true)
    p = np.clip(p_true + rng.normal(0, noise, n), 1e-4, 1 - 1e-4)
    return y, p


# --------------------------------------------------------------- operating
def test_alert_budget_controls_alert_volume():
    _, p = _synthetic()
    for budget in (5, 10, 25):
        t = operating.threshold_for_alert_budget(p, budget)
        assert abs((p >= t).mean() - budget / 100) < 0.01


def test_number_needed_to_evaluate_is_the_inverse_of_ppv():
    y, p = _synthetic()
    point = operating.operating_point(y, p, np.zeros(int(y.sum())), 10)
    assert abs(point["number_needed_to_evaluate"] - 1 / point["ppv"]) < 0.1


def test_looser_budget_trades_precision_for_recall():
    y, p = _synthetic()
    tight = operating.operating_point(y, p, np.zeros(int(y.sum())), 5)
    loose = operating.operating_point(y, p, np.zeros(int(y.sum())), 25)
    assert loose["sensitivity"] > tight["sensitivity"]
    assert loose["ppv"] < tight["ppv"]


# ------------------------------------------------------------- calibration
def test_perfectly_calibrated_model_has_slope_one():
    y, p = _synthetic(noise=0.0)
    intercept, slope = calibration.cox_calibration(y, p)
    assert abs(slope - 1) < 0.15
    assert abs(intercept) < 0.15


def test_overconfident_model_has_slope_below_one():
    """Stretching predictions toward 0 and 1 is the overfitting signature."""
    y, p = _synthetic()
    stretched = 1 / (1 + np.exp(-2.5 * np.log(p / (1 - p))))
    _, slope = calibration.cox_calibration(y, stretched)
    assert slope < 0.8


def test_ece_is_near_zero_when_calibrated():
    y, p = _synthetic()
    assert calibration.expected_calibration_error(y, p) < 0.03


# ------------------------------------------------------------ net benefit
def test_useless_model_does_not_beat_the_default_policies():
    rng = np.random.default_rng(0)
    y = rng.binomial(1, 0.1, 4000)
    noise = rng.uniform(0, 1, 4000)
    assert netbenefit.summarise(y, noise)["status"] == "FAIL"


def test_informative_model_beats_the_default_policies():
    y, p = _synthetic()
    assert netbenefit.summarise(y, p)["status"] == "PASS"


def test_net_benefit_of_treat_all_equals_prevalence_at_zero_threshold():
    y, p = _synthetic()
    curve = netbenefit.net_benefit(y, p, np.array([1e-9]))
    assert abs(curve["net_benefit_treat_all"].iloc[0] - y.mean()) < 1e-3


# --------------------------------------------------------------- subgroups
def test_small_strata_get_wide_intervals():
    y, p = _synthetic(n=300)
    _, lo, hi = subgroups.bootstrap_auc_ci(y, p, n_boot=200)
    _, lo_big, hi_big = subgroups.bootstrap_auc_ci(*_synthetic(n=6000), n_boot=200)
    assert (hi - lo) > (hi_big - lo_big)

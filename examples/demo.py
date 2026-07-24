"""Four models. The harness should pass one and block three, for three
different reasons. This is the package's own acceptance test.

    python examples/demo.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from clinval import report  # noqa: E402
from clinval.config import Gates, settings  # noqa: E402
from clinval.harness import validate  # noqa: E402
from clinval.simulate import simulate_cohort  # noqa: E402

SEED = 17


def fit_predict(train, test):
    model = HistGradientBoostingClassifier(
        max_depth=4, learning_rate=0.07, max_iter=250, random_state=SEED
    ).fit(_numeric(train.X), train.y)
    return model.predict_proba(_numeric(test.X))[:, 1]


def _numeric(X):
    return X.apply(lambda s: s if s.dtype.kind in "fi" else s.astype("category").cat.codes)


def scenario_honest():
    """Clean features, patient-level split, prediction made early."""
    cohort = simulate_cohort(seed=SEED, assessment_hour=6, informative_lactate_missingness=False)
    train, test, (tr_ids, te_ids) = cohort.split_by_patient(seed=SEED)
    return test, fit_predict(train, test), tr_ids, te_ids, None


def scenario_treatment_leakage():
    """`antibiotics_ordered` is in the feature set. AUC looks superb."""
    cohort = simulate_cohort(seed=SEED, assessment_hour=6, include_treatment_feature=True)
    train, test, (tr_ids, te_ids) = cohort.split_by_patient(seed=SEED)
    return (
        test,
        fit_predict(train, test),
        tr_ids,
        te_ids,
        {"antibiotics_ordered": "antibiotics_time"},
    )


def scenario_patient_overlap():
    """Split by row instead of by patient -- the classic silent inflation."""
    cohort = simulate_cohort(seed=SEED, assessment_hour=6, informative_lactate_missingness=False)
    rng = np.random.default_rng(SEED)
    mask = rng.random(len(cohort.frame)) < 0.7
    train, test = cohort._subset(mask), cohort._subset(~mask)
    return (
        test,
        fit_predict(train, test),
        set(train.frame.patient_id),
        set(test.frame.patient_id),
        None,
    )


def scenario_late_alarm():
    """Same modelling, but the prediction is anchored 22 hours into the stay --
    close enough to onset that the alert arrives too late to act on."""
    cohort = simulate_cohort(seed=SEED, assessment_hour=22, informative_lactate_missingness=False)
    train, test, (tr_ids, te_ids) = cohort.split_by_patient(seed=SEED)
    return test, fit_predict(train, test), tr_ids, te_ids, None


SCENARIOS = {
    "Honest baseline": scenario_honest,
    "Honest, 20 alerts per 100": scenario_honest,
    "Treatment leakage": scenario_treatment_leakage,
    "Patient overlap": scenario_patient_overlap,
    "Late alarm": scenario_late_alarm,
}


def main() -> int:
    rows = []
    for name, build in SCENARIOS.items():
        # The alert budget is a hospital decision, not a model property. The
        # same model is judged twice, against two different funded capacities.
        gates = Gates(alerts_per_100_encounters=20.0) if "20 alerts" in name else Gates()
        test, preds, tr_ids, te_ids, feature_times = build()
        result = validate(
            test,
            preds,
            gates,
            train_patients=tr_ids,
            test_patients=te_ids,
            feature_time_cols=feature_times,
            seed=SEED,
        )
        report.write(result, name, settings.reports_dir)
        rows.append((name, result))

    width = max(len(n) for n in SCENARIOS) + 2
    print(f"\n{'scenario'.ljust(width)}{'AUC':>7}{'PPV':>7}{'lead h':>8}  verdict / blockers")
    print("-" * (width + 60))
    for name, result in rows:
        h = result.headline
        print(
            f"{name.ljust(width)}"
            f"{h['auc']:>7.3f}"
            f"{h['ppv_at_budget']:>7.2f}"
            f"{(h['median_lead_time_hours'] or 0):>8.1f}"
            f"  {result.verdict}"
            f"{'  <- ' + ', '.join(result.blockers) if result.blockers else ''}"
            f"{'  (' + ', '.join(result.warnings) + ')' if result.warnings else ''}"
        )
    print(f"\nreports written to {settings.reports_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

import numpy as np
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier

from clinval.simulate import simulate_cohort

SEED = 17


def numeric(X):
    return X.apply(lambda s: s if s.dtype.kind in "fi" else s.astype("category").cat.codes)


@pytest.fixture(scope="session")
def clean_cohort():
    return simulate_cohort(
        n_patients=3000, seed=SEED, assessment_hour=6, informative_lactate_missingness=False
    )


@pytest.fixture(scope="session")
def fitted(clean_cohort):
    train, test, ids = clean_cohort.split_by_patient(seed=SEED)
    model = HistGradientBoostingClassifier(
        max_depth=4, learning_rate=0.07, max_iter=200, random_state=SEED
    ).fit(numeric(train.X), train.y)
    preds = model.predict_proba(numeric(test.X))[:, 1]
    return test, np.asarray(preds), ids

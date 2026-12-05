import numpy as np
import pytest

from dfr.data import BINARY, BOUNDS, DEMOGRAPHIC, FEATURES, NUMERIC, ORDINAL, PERTURBABLE
from dfr.perturb import corrupt, mcar, mnar


@pytest.fixture(scope="module")
def X(cohort_2015):
    return cohort_2015[FEATURES].sample(20000, random_state=0).reset_index(drop=True)


@pytest.fixture(scope="module")
def risk_sign(cohort_2015):
    return {c: np.sign(np.corrcoef(cohort_2015[c], cohort_2015.y)[0, 1]) or 1.0 for c in PERTURBABLE}


@pytest.mark.parametrize("rate", [0.05, 0.10, 0.20])
def test_mcar_rate_and_demographics_untouched(X, rng, rate):
    out = mcar(X, rate, rng)
    assert out[PERTURBABLE].isna().values.mean() == pytest.approx(rate, abs=0.01)
    assert out[DEMOGRAPHIC].equals(X[DEMOGRAPHIC])


@pytest.mark.parametrize("rate", [0.05, 0.10, 0.20])
def test_mnar_mean_rate_and_self_masking(X, rng, risk_sign, rate):
    out = mnar(X, rate, rng, risk_sign)
    assert out[PERTURBABLE].isna().values.mean() == pytest.approx(rate, abs=0.02)
    assert out[DEMOGRAPHIC].equals(X[DEMOGRAPHIC])
    # high BMI (risk-increasing) must be withheld more often than low BMI
    hi = X.BMI >= X.BMI.quantile(0.75)
    lo = X.BMI <= X.BMI.quantile(0.25)
    assert out.loc[hi, "BMI"].isna().mean() > 2 * out.loc[lo, "BMI"].isna().mean()


def test_corruption_stays_in_valid_survey_domain(X, rng):
    out = corrupt(X, 0.20, rng)
    assert out[DEMOGRAPHIC].equals(X[DEMOGRAPHIC])
    assert set(np.unique(out[BINARY].values)) <= {0.0, 1.0}
    for c in NUMERIC + ORDINAL:
        lo, hi = BOUNDS[c]
        assert out[c].between(lo, hi).all(), c
        assert (out[c] == out[c].round()).all(), c
    changed = (out[BINARY] != X[BINARY]).values.mean()
    assert changed == pytest.approx(0.20, abs=0.01)

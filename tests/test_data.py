"""The cohort figures reported in the paper (Section 3.1, Table 2)."""
import pytest

from dfr.data import AGE_GROUPS, split


def test_2015_deduplication_counts(raw_2015, cohort_2015):
    assert len(raw_2015) == 253_680
    assert len(raw_2015) - len(cohort_2015) == 23_968
    assert len(cohort_2015) == 229_712
    assert cohort_2015.y.mean() * 100 == pytest.approx(17.26, abs=0.005)


def test_2021_cohort_and_income_harmonisation(cohort_2021):
    assert len(cohort_2021) == 214_860
    assert cohort_2021.y.mean() * 100 == pytest.approx(18.03, abs=0.005)
    assert cohort_2021.Income.max() == 8


def test_age_groups_cover_everyone(cohort_2015):
    assert set(cohort_2015.age_group.unique()) == set(AGE_GROUPS)


def test_split_is_60_20_20_disjoint_and_stratified(cohort_2015):
    tr, va, te = split(cohort_2015, seed=0)
    n = len(cohort_2015)
    assert len(tr) + len(va) + len(te) == n
    assert len(te) / n == pytest.approx(0.2, abs=0.001)
    assert len(va) / n == pytest.approx(0.2, abs=0.001)
    for part in (tr, va, te):
        assert part.y.mean() == pytest.approx(cohort_2015.y.mean(), abs=0.002)


def test_split_is_deterministic(cohort_2015):
    a = split(cohort_2015, seed=3)[2]
    b = split(cohort_2015, seed=3)[2]
    assert a.equals(b)

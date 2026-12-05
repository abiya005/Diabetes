"""Shared fixtures: the real cohorts (loaded once) and small reproducible samples."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dfr.data import load_2015, load_2021  # noqa: E402

D15, D21 = ROOT / "data" / "brfss2015.csv", ROOT / "data" / "brfss2021.csv"


@pytest.fixture(scope="session")
def cohort_2015():
    return load_2015(str(D15))


@pytest.fixture(scope="session")
def cohort_2021():
    return load_2021(str(D21))


@pytest.fixture(scope="session")
def raw_2015():
    return load_2015(str(D15), dedup=False)


@pytest.fixture
def rng():
    return np.random.default_rng(0)


@pytest.fixture
def scored(rng):
    """Synthetic outcome, informative scores and four groups with different base rates."""
    n = 4000
    groups = rng.choice(["a", "b", "c", "d"], n)
    base = pd.Series(groups).map({"a": 0.05, "b": 0.15, "c": 0.25, "d": 0.4}).values
    y = (rng.random(n) < base).astype(int)
    p = np.clip(0.6 * y + 0.4 * rng.random(n), 0, 1)
    return y, p, groups

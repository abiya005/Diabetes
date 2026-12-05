"""Test-time input perturbations. All operate on raw (unscaled) features and never touch Age or Sex."""
import numpy as np
import pandas as pd

from .data import BINARY, BOUNDS, NUMERIC, ORDINAL, PERTURBABLE


def mcar(X: pd.DataFrame, rate: float, rng) -> pd.DataFrame:
    out = X.copy()
    mask = rng.random((len(X), len(PERTURBABLE))) < rate
    out[PERTURBABLE] = out[PERTURBABLE].mask(mask)
    return out


def mnar(X: pd.DataFrame, rate: float, rng, risk_sign: dict) -> pd.DataFrame:
    """Self-masking MNAR: the more a value points toward diabetes risk, the likelier it is missing.
    P(missing) = 2 * rate * risk-oriented percentile rank, so the mean rate equals `rate`."""
    out = X.copy()
    for c in PERTURBABLE:
        r = X[c].rank(pct=True, method="average").values
        r = r if risk_sign[c] > 0 else 1 - r + 1 / len(r)
        out.loc[rng.random(len(X)) < np.clip(2 * rate * r, 0, 1), c] = np.nan
    return out


def corrupt(X: pd.DataFrame, rate: float, rng) -> pd.DataFrame:
    """Respondent error: binary flips, +/-1 ordinal shifts, Gaussian jitter (0.25 SD) on counts/BMI.
    Every corrupted value is rounded and clipped back into its valid survey domain."""
    out = X.copy(); n = len(X)
    for c in BINARY:
        m = rng.random(n) < rate
        out.loc[m, c] = 1 - out.loc[m, c]
    for c in ORDINAL:
        m = rng.random(n) < rate
        out.loc[m, c] = (out.loc[m, c] + rng.choice([-1, 1], m.sum())).clip(*BOUNDS[c])
    for c in NUMERIC:
        m = rng.random(n) < rate
        jit = rng.normal(0, 0.25 * X[c].std(), m.sum())
        out.loc[m, c] = np.round(out.loc[m, c] + jit).clip(*BOUNDS[c])
    return out


PERTURBATIONS = {"MCAR": mcar, "MNAR": mnar, "Corruption": corrupt}
LEVELS = [0.05, 0.10, 0.20]

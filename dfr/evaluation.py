"""Single source of truth for scores, thresholds, metrics, group gaps and statistical tests."""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
                             roc_auc_score, roc_curve)


def scores(model, X) -> np.ndarray:
    return model.predict_proba(X)[:, 1]


def select_threshold(y, p, rule: str = "sens80") -> float:
    """Operating point chosen on VALIDATION data and applied unchanged to test data."""
    if rule == "default":
        return 0.5
    fpr, tpr, thr = roc_curve(y, p)
    if rule == "youden":
        return float(thr[np.argmax(tpr - fpr)])
    if rule == "sens80":
        return float(thr[np.argmax(tpr >= 0.80)])
    raise ValueError(rule)


def metrics(y, p, t, probabilistic: bool = True) -> dict:
    y = np.asarray(y); p = np.asarray(p)
    yhat = (p >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    two = len(np.unique(y)) > 1
    out = {"n": len(y), "prevalence": y.mean(),
           "AUC": roc_auc_score(y, p) if two else np.nan,
           "AUPRC": average_precision_score(y, p) if two else np.nan,
           "Recall": tp / (tp + fn) if tp + fn else np.nan,
           "FNR": fn / (tp + fn) if tp + fn else np.nan,
           "FPR": fp / (fp + tn) if fp + tn else np.nan,
           "Specificity": tn / (fp + tn) if fp + tn else np.nan,
           "Precision": tp / (tp + fp) if tp + fp else np.nan,
           "Accuracy": (tp + tn) / len(y),
           "SelectionRate": yhat.mean()}
    out["F1"] = (2 * out["Precision"] * out["Recall"] / (out["Precision"] + out["Recall"])
                 if tp else 0.0)
    if probabilistic:
        out["Brier"] = brier_score_loss(y, p)
        out["CalInLarge"] = p.mean() - y.mean()       # mean predicted minus observed
    return out


def by_group(y, p, t, groups, probabilistic=True):
    """Per-group metrics (long rows) and max-min gaps: EOD = gap in Recall, DPD = gap in SelectionRate."""
    groups = np.asarray(groups)
    rows = {g: metrics(np.asarray(y)[groups == g], np.asarray(p)[groups == g], t, probabilistic)
            for g in sorted(np.unique(groups))}
    gap = lambda k: max(r[k] for r in rows.values()) - min(r[k] for r in rows.values())
    gaps = {"EOD": gap("Recall"), "FPRgap": gap("FPR"), "DPD": gap("SelectionRate"),
            "AUCgap": gap("AUC")}
    gaps["EOdds"] = max(gaps["EOD"], gaps["FPRgap"])
    return rows, gaps


# ---------------------------------------------------------------- statistics
def bootstrap_ci(fn, *arrays, n_boot=1000, seed=0, alpha=0.05):
    """Percentile bootstrap CI for any statistic fn(*resampled_arrays)."""
    rng = np.random.default_rng(seed)
    n = len(arrays[0]); vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        vals.append(fn(*[np.asarray(a)[idx] for a in arrays]))
    return float(np.nanpercentile(vals, 100 * alpha / 2)), float(np.nanpercentile(vals, 100 * (1 - alpha / 2)))


def _midrank(x):
    j = np.argsort(x); z = x[j]; n = len(x); t = np.zeros(n); i = 0
    while i < n:
        k = i
        while k < n and z[k] == z[i]:
            k += 1
        t[i:k] = 0.5 * (i + k - 1) + 1; i = k
    out = np.empty(n); out[j] = t
    return out


def delong_paired(y, p1, p2):
    """DeLong test for two correlated AUCs (fast algorithm of Sun & Xu, 2014). Returns (diff, z, p)."""
    y = np.asarray(y); pos, neg = y == 1, y == 0
    m, n = pos.sum(), neg.sum(); aucs, v01, v10 = [], [], []
    for p in (np.asarray(p1), np.asarray(p2)):
        tx, ty, tz = _midrank(p[pos]), _midrank(p[neg]), _midrank(np.r_[p[pos], p[neg]])
        aucs.append(tz[:m].sum() / (m * n) - (m + 1) / (2 * n))
        v01.append((tz[:m] - tx) / n); v10.append(1 - (tz[m:] - ty) / m)
    s = np.cov(np.vstack(v01)) / m + np.cov(np.vstack(v10)) / n
    var = s[0, 0] + s[1, 1] - 2 * s[0, 1]
    z = (aucs[0] - aucs[1]) / np.sqrt(var)
    return aucs[0] - aucs[1], float(z), float(2 * stats.norm.sf(abs(z)))


def recall_gap(y, yhat, groups):
    """Fast EOD: max-min group recall (vectorised; used inside resampling loops)."""
    codes, g = np.unique(groups, return_inverse=True)
    pos = np.bincount(g, weights=(y == 1), minlength=len(codes))
    tp = np.bincount(g, weights=(y == 1) & (yhat == 1), minlength=len(codes))
    r = tp / np.maximum(pos, 1)
    return float(r.max() - r.min())


def auc_gap(y, p, groups):
    vals = [roc_auc_score(y[groups == g], p[groups == g]) for g in np.unique(groups)]
    return float(max(vals) - min(vals))


def permutation_gap_test(y, p, t, groups, stat="EOD", n_perm=1000, seed=0):
    """H0: group labels are exchangeable. Statistic = max-min gap in recall (EOD) or in AUC;
    one-sided p-value (observed >= null)."""
    rng = np.random.default_rng(seed); y = np.asarray(y); p = np.asarray(p); groups = np.asarray(groups)
    yhat = (p >= t).astype(int)
    fn = (lambda g: recall_gap(y, yhat, g)) if stat == "EOD" else (lambda g: auc_gap(y, p, g))
    obs = fn(groups); null = np.array([fn(rng.permutation(groups)) for _ in range(n_perm)])
    return obs, (1 + np.sum(null >= obs)) / (n_perm + 1)


def holm(pvals) -> np.ndarray:
    p = np.asarray(pvals, float); order = np.argsort(p); m = len(p)
    adj = np.empty(m); running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i]); adj[i] = min(1.0, running)
    return adj

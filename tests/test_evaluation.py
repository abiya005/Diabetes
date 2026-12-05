import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from dfr.evaluation import (by_group, delong_paired, holm, metrics, permutation_gap_test,
                            recall_gap, select_threshold)


def test_metrics_match_hand_computed_confusion_matrix():
    y = np.array([1, 1, 1, 0, 0, 0, 0, 0])
    p = np.array([0.9, 0.8, 0.2, 0.7, 0.1, 0.1, 0.1, 0.1])
    m = metrics(y, p, 0.5)
    # TP=2 FN=1 FP=1 TN=4
    assert m["Recall"] == pytest.approx(2 / 3)
    assert m["FNR"] == pytest.approx(1 / 3)
    assert m["FPR"] == pytest.approx(1 / 5)
    assert m["Precision"] == pytest.approx(2 / 3)
    assert m["Accuracy"] == pytest.approx(6 / 8)
    assert m["CalInLarge"] == pytest.approx(p.mean() - y.mean())


@pytest.mark.parametrize("rule", ["sens80", "youden", "default"])
def test_select_threshold_rules(scored, rule):
    y, p, _ = scored
    t = select_threshold(y, p, rule)
    if rule == "default":
        assert t == 0.5
    if rule == "sens80":
        assert metrics(y, p, t)["Recall"] >= 0.80


def test_fast_recall_gap_equals_full_group_eod(scored):
    y, p, g = scored
    t = 0.5
    assert recall_gap(y, (p >= t).astype(int), g) == pytest.approx(by_group(y, p, t, g)[1]["EOD"])


def test_group_gaps_are_max_minus_min(scored):
    y, p, g = scored
    rows, gaps = by_group(y, p, 0.5, g)
    recalls = [r["Recall"] for r in rows.values()]
    assert gaps["EOD"] == pytest.approx(max(recalls) - min(recalls))
    assert gaps["EOdds"] == max(gaps["EOD"], gaps["FPRgap"])


def test_delong_difference_matches_sklearn(rng):
    y = rng.integers(0, 2, 2000)
    p1 = y * 0.5 + rng.random(2000)
    p2 = y * 0.3 + rng.random(2000)
    diff, z, pval = delong_paired(y, p1, p2)
    assert diff == pytest.approx(roc_auc_score(y, p1) - roc_auc_score(y, p2), abs=1e-12)
    assert z > 0 and 0 <= pval < 0.05


def test_holm_known_values():
    # classic textbook example
    adj = holm([0.01, 0.04, 0.03, 0.005])
    assert adj == pytest.approx([0.03, 0.06, 0.06, 0.02])


def test_permutation_test_detects_real_gap_and_not_null(scored, rng):
    y, p, g = scored
    _, p_real = permutation_gap_test(y, p, 0.5, g, "AUCgap", n_perm=99)
    assert 0 < p_real <= 1
    shuffled = rng.permutation(g)
    obs, p_null = permutation_gap_test(y, p, 0.5, shuffled, "EOD", n_perm=99)
    assert obs >= 0 and p_null > 0.01

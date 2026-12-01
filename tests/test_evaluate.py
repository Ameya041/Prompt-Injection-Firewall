"""Metric helpers: thresholds at a fixed false-positive rate and model comparison."""
import numpy as np

from promptfirewall.evaluate import (evaluate_scores, paired_bootstrap_difference, threshold_for_fpr,
                                     threshold_max_f1, tpr_at_fpr, wilson_interval)


def _toy(n=2000, seed=0, separation=2.0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.1).astype(int)
    scores = rng.normal(0, 1, n) + separation * y
    return y, scores


def test_threshold_for_fpr_respects_the_budget():
    y, s = _toy()
    for target in (0.01, 0.05):
        thr = threshold_for_fpr(y, s, target)
        fpr = ((s >= thr) & (y == 0)).sum() / (y == 0).sum()
        assert fpr <= target
        # the budget is used: one step lower would exceed it
        benign_sorted = np.sort(s[y == 0])[::-1]
        k = int(np.floor(target * len(benign_sorted)))
        assert ((s >= benign_sorted[k]) & (y == 0)).sum() == k + 1


def test_threshold_max_f1_is_at_least_as_good_as_a_fixed_cut():
    y, s = _toy()
    best = evaluate_scores(y, s, threshold_max_f1(y, s))["f1"]
    assert best >= evaluate_scores(y, s, 1.0)["f1"]
    assert best >= evaluate_scores(y, s, 0.0)["f1"]


def test_confusion_counts_add_up():
    y, s = _toy()
    m = evaluate_scores(y, s, 1.0)
    assert m["tp"] + m["fn"] == y.sum()
    assert m["tn"] + m["fp"] == (y == 0).sum()
    assert 0.0 <= m["tpr_at_1pct_fpr"] <= m["tpr_at_5pct_fpr"] <= 1.0
    assert abs(m["tpr_at_1pct_fpr"] - tpr_at_fpr(y, s, 0.01)) < 1e-12


def test_paired_bootstrap_detects_a_better_model_and_no_difference():
    y, good = _toy(separation=2.5)
    rng = np.random.default_rng(1)
    worse = good + rng.normal(0, 2.0, len(good))          # the same scores with heavy noise
    better = paired_bootstrap_difference(y, good, worse, n_boot=200, seed=0)
    assert better["pr_auc"]["diff"] > 0 and better["pr_auc"]["lo"] > 0
    same = paired_bootstrap_difference(y, good, good, n_boot=50, seed=0)
    assert same["pr_auc"]["diff"] == 0 and same["pr_auc"]["lo"] == 0 == same["pr_auc"]["hi"]


def test_wilson_interval_contains_the_estimate():
    lo, hi = wilson_interval(3, 339)
    assert 0 <= lo < 3 / 339 < hi <= 1
    assert wilson_interval(0, 0) == (0.0, 0.0)

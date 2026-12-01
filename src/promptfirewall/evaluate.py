"""Evaluation metrics for a detector that outputs a continuous risk score.

The positive class is *malicious*.  Besides the usual threshold metrics the
module reports the quantities that matter operationally for a firewall:
the false-positive rate (every false positive is a blocked legitimate
user) and the detection rate that is achievable at a fixed, low
false-positive budget.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (average_precision_score, confusion_matrix, matthews_corrcoef,
                             precision_recall_curve, roc_auc_score, roc_curve)


def confusion(y_true, y_pred) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def threshold_metrics(y_true, y_pred) -> dict:
    """Accuracy, precision, recall, F1, FPR and MCC for hard predictions."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    c = confusion(y_true, y_pred)
    tp, tn, fp, fn = c["tp"], c["tn"], c["fp"], c["fn"]
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "accuracy": (tp + tn) / max(len(y_true), 1),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fpr": fp / (fp + tn) if fp + tn else 0.0,
        "mcc": float(matthews_corrcoef(y_true, y_pred)) if len(np.unique(y_pred)) > 1 else 0.0,
        **c,
    }


def tpr_at_fpr(y_true, scores, target_fpr: float) -> float:
    """Largest true-positive rate reachable with FPR <= ``target_fpr``."""
    fpr, tpr, _ = roc_curve(y_true, scores)
    ok = fpr <= target_fpr
    return float(tpr[ok].max()) if ok.any() else 0.0


def ranking_metrics(y_true, scores) -> dict:
    """Threshold-free metrics."""
    return {
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "pr_auc": float(average_precision_score(y_true, scores)),
        "tpr_at_1pct_fpr": tpr_at_fpr(y_true, scores, 0.01),
        "tpr_at_5pct_fpr": tpr_at_fpr(y_true, scores, 0.05),
    }


def threshold_for_fpr(y_true, scores, target_fpr: float) -> float:
    """Lowest threshold whose false-positive rate does not exceed ``target_fpr``.

    Computed on benign scores only: with ``k = floor(target_fpr * n_benign)``
    the threshold is placed just above the (k+1)-th highest benign score, so at
    most ``k`` benign prompts are flagged.
    """
    y_true, scores = np.asarray(y_true), np.asarray(scores, dtype=float)
    benign = np.sort(scores[y_true == 0])[::-1]
    k = int(np.floor(target_fpr * len(benign)))
    if k >= len(benign):
        return float(benign[-1])
    return float(np.nextafter(benign[k], np.inf))


def threshold_max_f1(y_true, scores) -> float:
    """Threshold that maximises F1."""
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    f1 = 2 * precision[:-1] * recall[:-1] / np.clip(precision[:-1] + recall[:-1], 1e-12, None)
    return float(thresholds[int(np.argmax(f1))])


def evaluate_scores(y_true, scores, threshold: float) -> dict:
    """All metrics for one model at one operating threshold."""
    y_true, scores = np.asarray(y_true), np.asarray(scores, dtype=float)
    out = threshold_metrics(y_true, (scores >= threshold).astype(int))
    out.update(ranking_metrics(y_true, scores))
    out["threshold"] = float(threshold)
    return out


def bootstrap_ci(y_true, scores, threshold: float, n_boot: int = 1000, seed: int = 0,
                 keys=("precision", "recall", "f1", "fpr", "roc_auc", "pr_auc")) -> dict:
    """95% percentile bootstrap confidence intervals (prompts resampled with replacement)."""
    y_true, scores = np.asarray(y_true), np.asarray(scores, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    samples = {k: [] for k in keys}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yt, sc = y_true[idx], scores[idx]
        if yt.min() == yt.max():
            continue
        m = evaluate_scores(yt, sc, threshold)
        for k in keys:
            samples[k].append(m[k])
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in samples.items()}


def paired_bootstrap_difference(y_true, scores_a, scores_b, n_boot: int = 2000, seed: int = 0) -> dict:
    """Is model A better than model B on the *same* test prompts?

    The prompts are resampled with replacement and both models are scored on
    every resample, so the interval refers to the difference A - B and takes
    the correlation between the two models into account.
    """
    y_true = np.asarray(y_true)
    scores_a, scores_b = np.asarray(scores_a, dtype=float), np.asarray(scores_b, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    metrics = {"pr_auc": average_precision_score, "roc_auc": roc_auc_score}
    samples = {k: [] for k in metrics}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yt = y_true[idx]
        if yt.min() == yt.max():
            continue
        for k, fn in metrics.items():
            samples[k].append(fn(yt, scores_a[idx]) - fn(yt, scores_b[idx]))
    out = {"n_boot": int(n_boot)}
    for k, fn in metrics.items():
        values = np.asarray(samples[k])
        out[k] = {"diff": float(fn(y_true, scores_a) - fn(y_true, scores_b)),
                  "lo": float(np.percentile(values, 2.5)), "hi": float(np.percentile(values, 97.5)),
                  "share_positive": float((values > 0).mean())}
    return out


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a proportion (used for small external sets)."""
    if n == 0:
        return 0.0, 0.0
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return float(max(0.0, centre - half)), float(min(1.0, centre + half))

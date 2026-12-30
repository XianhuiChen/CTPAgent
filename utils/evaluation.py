"""Metrics used for every table: bootstrap mean ± SD, validation-chosen F1 threshold, paired bootstrap CIs."""
import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score


def metrics(y, p, thr, n_boot=100, seed=0):
    """F1 (at thr), PR-AUC (average precision), and ROC-AUC as mean ± SD over n_boot test resamples."""
    y, p = np.asarray(y).astype(int), np.asarray(p)
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        rows.append((f1_score(y[i], p[i] >= thr), average_precision_score(y[i], p[i]), roc_auc_score(y[i], p[i])))
    out = dict(n=int(len(y)), pos=int(y.sum()), neg=int(len(y) - y.sum()), threshold=float(thr))
    if not rows:  # only one class in the test subset: nothing can be scored
        return out
    r = np.array(rows)
    for j, k in enumerate(["f1", "pr_auc", "roc_auc"]):
        out[k], out[k + "_sd"] = float(r[:, j].mean()), float(r[:, j].std())
    out["roc_auc_point"] = float(roc_auc_score(y, p))
    return out


def subgroup_auc(y, p, completed):
    """ROC-AUC of success vs completed-without-success, and of success vs terminated."""
    y, p, completed = np.asarray(y).astype(int), np.asarray(p), np.asarray(completed).astype(bool)
    out = {}
    for k, m in (("success_vs_completed_negative", completed), ("success_vs_terminated", (y == 1) | ~completed)):
        if len(set(y[m])) == 2:
            out[k] = float(roc_auc_score(y[m], p[m]))
    return out


def best_threshold(y, p):
    """Threshold in 0.05, 0.10, ..., 0.95 with the highest F1 (applied to the validation split only)."""
    y = np.asarray(y).astype(int)
    if y.min() == y.max():
        return 0.5
    grid = np.arange(0.05, 0.96, 0.05)
    return float(grid[int(np.argmax([f1_score(y, p >= t) for t in grid]))])


def paired_bootstrap(y, p, q, n=1000, seed=0):
    """95% CI of ROC-AUC(p) - ROC-AUC(q) over paired test resamples."""
    y, p, q = np.asarray(y).astype(int), np.asarray(p), np.asarray(q)
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        d.append(roc_auc_score(y[i], p[i]) - roc_auc_score(y[i], q[i]))
    lo, hi = np.percentile(d, [2.5, 97.5])
    return dict(diff=float(roc_auc_score(y, p) - roc_auc_score(y, q)), ci_low=float(lo), ci_high=float(hi))

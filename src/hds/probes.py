"""Training and evaluating linear probes (logistic regression) on extracted features."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def make_probe(C: float = 0.05):
    """Standardise features, then L2-regularised logistic regression.

    Small C = strong regularisation: important when features (2048) outnumber
    training sentences. class_weight='balanced' handles the rare positive class.
    """
    return make_pipeline(StandardScaler(),
                         LogisticRegression(C=C, max_iter=3000, class_weight="balanced"))


def grouped_split(groups, test_size: float = 0.2, seed: int = 0):
    """Train/validation indices with no group (e.g. source document) in both."""
    groups = np.asarray(groups)
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    return next(gss.split(np.zeros(len(groups)), groups=groups))


def scores(y, p) -> dict:
    y = np.asarray(y)
    return {"auroc": float(roc_auc_score(y, p)),
            "auprc": float(average_precision_score(y, p)),
            "base_rate": float(y.mean()),        # AUPRC of a random detector
            "n": int(len(y))}


def fit_eval(X_tr, y_tr, X_te, y_te, C: float = 0.05):
    clf = make_probe(C).fit(X_tr, y_tr)
    p = clf.predict_proba(X_te)[:, 1]
    return clf, p, scores(y_te, p)


def layer_sweep(X_by_layer: dict, y, tr, te, C: float = 0.05) -> list[dict]:
    """One probe per layer. X_by_layer[L] has shape (n, d)."""
    y = np.asarray(y)
    rows = []
    for L in sorted(X_by_layer):
        X = X_by_layer[L]
        _, _, s = fit_eval(X[tr], y[tr], X[te], y[te], C)
        rows.append({"layer": L, **s})
    return rows


def shuffled_control(X, y, tr, te, seed: int = 0, C: float = 0.05) -> dict:
    """Train on shuffled labels. Should score ~0.5 AUROC; if not, something leaks."""
    y = np.asarray(y)
    y_shuf = y.copy()
    y_shuf[tr] = np.random.default_rng(seed).permutation(y[tr])
    return fit_eval(X[tr], y_shuf[tr], X[te], y[te], C)[2]


def pick_threshold(y, p, target_recall: float = 0.8) -> float:
    """Highest threshold that still catches `target_recall` of positives.

    Pick this on validation data, never on the test set.
    """
    prec, rec, thr = precision_recall_curve(y, p)
    ok = np.where(rec[:-1] >= target_recall)[0]
    return float(thr[ok[-1]]) if len(ok) else float(thr[0])


def operating_point(y, p, t: float) -> dict:
    y, f = np.asarray(y).astype(bool), np.asarray(p) >= t
    tp, fp, fn = int((f & y).sum()), int((f & ~y).sum()), int((~f & y).sum())
    return {"threshold": t, "recall": tp / max(tp + fn, 1),
            "precision": tp / max(tp + fp, 1), "flag_rate": float(f.mean())}

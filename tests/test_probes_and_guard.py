import numpy as np
import pytest

from hds.guard import ABSTAIN_MSG, guard
from hds.probes import (fit_eval, grouped_split, operating_point, pick_threshold,
                        shuffled_control)


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    n, d = 600, 50
    y = (rng.random(n) < 0.3).astype(int)
    direction = rng.normal(size=d)
    X = rng.normal(size=(n, d)) + np.outer(y * 1.5, direction / np.linalg.norm(direction)) * 2
    groups = np.arange(n) // 3            # 3 sentences per "document"
    return X, y, groups


def test_probe_finds_planted_direction(data):
    X, y, groups = data
    tr, te = grouped_split(groups)
    assert not set(groups[tr]) & set(groups[te])          # no document in both
    _, p, s = fit_eval(X[tr], y[tr], X[te], y[te])
    assert s["auroc"] > 0.9
    assert 0.35 < shuffled_control(X, y, tr, te)["auroc"] < 0.65


def test_threshold_meets_recall(data):
    X, y, groups = data
    tr, te = grouped_split(groups)
    _, p, _ = fit_eval(X[tr], y[tr], X[te], y[te])
    t = pick_threshold(y[te], p, 0.8)
    assert operating_point(y[te], p, t)["recall"] >= 0.8


def test_guard_modes():
    s, r = ["A.", "B.", "C."], [0.1, 0.9, 0.2]
    assert guard(s, r, 0.5, "flag") == "A. [unverified] B. C."
    assert guard(s, r, 0.5, "remove") == "A. C."
    assert guard(s, r, 0.5, "abstain") == ABSTAIN_MSG
    assert guard(s, r, 0.95, "abstain") == "A. B. C."

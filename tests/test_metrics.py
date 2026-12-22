import numpy as np
import pytest
from sklearn.metrics import f1_score, precision_score, recall_score

from wafer import metrics
from wafer.train import class_weights, epoch_order


def test_matches_sklearn():
    rng = np.random.default_rng(0)
    y, p = rng.integers(0, 9, 500), rng.integers(0, 9, 500)
    s = metrics.summarize(metrics.confusion(y, p))
    assert s["macro_f1"] == pytest.approx(f1_score(y, p, average="macro"))
    np.testing.assert_allclose(s["recall"], recall_score(y, p, average=None))
    np.testing.assert_allclose(s["precision"], precision_score(y, p, average=None))


def test_bootstrap_resamples_whole_lots():
    """All errors sit in one lot, so intervals must be wider than a per-wafer bootstrap."""
    lots = np.repeat(np.arange(20), 25)
    y = np.full(500, 8)
    pred = np.where(lots == 0, 0, 8)
    acc = metrics.bootstrap_by_lot(y, {"m": pred}, lots)["m"]["accuracy"]
    assert set(np.round((1 - acc) * 20, 6)) <= set(range(21))  # errors come 25 at a time
    lo, hi = metrics.ci95(acc)
    assert lo < 0.95 <= hi


def test_weights_average_to_one_and_oversampling_favours_rare():
    y = np.array([8] * 900 + [5] * 100)
    w = class_weights(y, 0.5)
    assert w[y].mean() == pytest.approx(1)
    assert w[5] / w[8] == pytest.approx(3)
    order = epoch_order(y, True, np.random.default_rng(0))
    assert (y[order] == 5).mean() == pytest.approx(0.25, abs=0.05)
    assert sorted(epoch_order(y, False, np.random.default_rng(0))) == list(range(1000))

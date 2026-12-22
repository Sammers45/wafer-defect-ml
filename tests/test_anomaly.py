import numpy as np
import pandas as pd
import pytest

from wafer import anomaly as A


def test_ewma_matches_hand_calculation():
    c = A.ewma_chart([1.0, 1.0, 2.0], lam=0.5, center=1.0, sigma=0.1)
    np.testing.assert_allclose(c["ewma"], [1.0, 1.0, 1.5])
    assert c["ucl"][0] == pytest.approx(1 + 3 * 0.1 * 0.5)
    assert c["ucl"][2] == pytest.approx(1 + 0.3 * np.sqrt(0.5 / 1.5 * (1 - 0.5**6)))
    assert c["flag"].tolist() == [False, False, True]


def test_ewma_catches_a_shift_and_is_quiet_before_it():
    rng = np.random.default_rng(0)
    x = np.r_[rng.normal(0.05, 0.01, 300), rng.normal(0.08, 0.01, 20)]
    flag = A.ewma_chart(x, center=0.05, sigma=0.01)["flag"].to_numpy()
    assert flag[:300].mean() < 0.02 and flag[303:].all()


def test_forest_flags_the_planted_wafers():
    rng = np.random.default_rng(0)
    x = rng.normal(0.05, 0.01, (2000, 14))
    x[:20] = 0.9
    _, flag = A.isolation_forest(x, contamination=0.01)
    assert flag[:20].all() and flag.sum() == 20


def test_lot_rule_needs_more_flags_than_chance():
    lot = np.repeat(np.arange(100), 25)
    flag = np.zeros(2500, bool)
    flag[::25] = True  # one per lot: normal
    flag[:12] = True  # lot 0: twelve
    assert A.flag_lots_from_wafers(lot, flag).pipe(lambda s: s[s].index.tolist()) == [0]


def test_precision_ignores_unlabelled_wafers():
    labels = np.array(["none", "Loc", "", "none"])
    r = A.precision_vs_labels(np.array([True, True, True, False]), labels)
    assert (r["flagged_labeled"], r["precision"]) == (2, 0.5)
    assert r["base_rate"] == pytest.approx(1 / 3)


def test_lots_are_ordered_by_index_not_by_name():
    meta = pd.DataFrame(
        {
            "lot_index": [10, 2],
            "lot": ["lot10", "lot2"],
            "wafer_id": [0, 1],
            "fail_rate": [0.1, 0.2],
            "label": ["", "none"],
        }
    )
    assert A.lot_table(meta)["lot"].tolist() == ["lot2", "lot10"]

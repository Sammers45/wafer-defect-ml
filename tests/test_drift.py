import numpy as np
import pandas as pd
import pytest

from wafer import drift as D


def test_psi_is_zero_for_same_mix_and_matches_formula():
    assert D.psi([100, 300], [1000, 3000]) == pytest.approx(0, abs=1e-4)
    p, q = np.array([0.5, 0.5]), np.array([0.9, 0.1])
    assert D.psi(p * 1e7, q * 1e7) == pytest.approx(((q - p) * np.log(q / p)).sum(), abs=1e-4)


def test_last_fifth_of_lots_is_new():
    lots = np.repeat(np.arange(100), 3)[::-1]
    assert set(lots[D.split_windows(lots)]) == set(range(80, 100))


def test_shift_is_scored_above_threshold_and_no_shift_below():
    rng = np.random.default_rng(0)

    def frame(rate, mix):
        n = 4000
        return pd.DataFrame(
            {
                "fail_rate": rng.beta(2, rate, n),
                "n_dies": rng.integers(500, 900, n),
                "pred": rng.choice(9, n, p=mix),
            }
        )

    flat = np.full(9, 1 / 9)
    skew = np.r_[0.6, np.full(8, 0.05)]
    same = D.drift_scores(frame(20, flat), frame(20, flat))
    moved = D.drift_scores(frame(20, flat), frame(8, skew))
    assert max(same["fail_rate_psi"], same["predicted_class_psi"]) < 0.05
    assert min(moved["fail_rate_psi"], moved["predicted_class_psi"]) > D.PSI_THRESHOLD

"""Synthetic wafers only. Nothing here reads the real dataset."""

import numpy as np
import pandas as pd
import pytest


def disc(h=20, w=20):
    y, x = np.mgrid[:h, :w]
    r = np.hypot((y + 0.5 - h / 2) / (h / 2), (x + 0.5 - w / 2) / (w / 2))
    return (r <= 1).astype(np.uint8), r


@pytest.fixture
def wafer():
    return disc()[0]


@pytest.fixture
def edge_ring():
    m, r = disc()
    m[(m == 1) & (r > 0.85)] = 2
    return m


@pytest.fixture
def center_blob():
    m, r = disc()
    m[r < 0.3] = 2
    return m


@pytest.fixture
def labeled_frame():
    """300 lots, 1 to 3 wafers each, imbalanced labels."""
    rng = np.random.default_rng(0)
    rows = []
    for lot in range(300):
        for _ in range(rng.integers(1, 4)):
            rows.append((f"lot{lot}", int(rng.choice([8, 8, 8, 8, 0, 3, 5]))))
    return pd.DataFrame(rows, columns=["lot", "y"])

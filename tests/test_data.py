import io
import pickle

import numpy as np
import pandas as pd
import pytest

from wafer import config as C
from wafer import data


def test_unpickler_refuses_unknown_globals():
    class Evil:
        def __reduce__(self):
            return (eval, ("1+1",))

    with pytest.raises(pickle.UnpicklingError, match="refusing"):
        data.WaferUnpickler(io.BytesIO(pickle.dumps(Evil())), None).load()


@pytest.mark.parametrize("order", ["C", "F"])
def test_unpickler_streams_maps_in_row_major_order(order):
    m = np.array([[0, 1, 2], [2, 1, 0]], np.uint8, order=order)
    seen = []
    data.WaferUnpickler(io.BytesIO(pickle.dumps(m, 3)), seen.append).load()
    np.testing.assert_array_equal(seen[0], m)


def test_resize_keeps_die_values_discrete_and_position(edge_ring):
    for size in (7, 64, 224):
        out = data.resize_nearest(edge_ring, size)
        assert out.shape == (size, size)
        assert set(np.unique(out)) <= {0, 1, 2}
    np.testing.assert_array_equal(data.resize_nearest(edge_ring, 20), edge_ring)
    np.testing.assert_array_equal(
        data.resize_nearest(edge_ring, 40), edge_ring.repeat(2, 0).repeat(2, 1)
    )


def test_split_never_shares_a_lot_and_is_about_70_15_15(labeled_frame):
    split = data.split_by_lot(labeled_frame)
    assert labeled_frame.assign(s=split).groupby("lot")["s"].nunique().max() == 1
    share = pd.Series(split).value_counts(normalize=True)
    assert share["train"] == pytest.approx(0.70, abs=0.03)
    assert share["test"] == pytest.approx(0.15, abs=0.03)
    for s in ("train", "val", "test"):
        assert set(labeled_frame["y"][split == s]) == {0, 3, 5, 8}


def test_clean_labeled_drops_tiny_duplicates_and_conflicts():
    meta = pd.DataFrame(
        {
            "label": ["none", "none", "Loc", "Donut", "Loc", "", "none"],
            "n_dies": [500, 500, 500, 500, 20, 500, 500],
            "map_hash": [1, 1, 2, 2, 3, 4, 5],
        }
    )
    out = data.clean_labeled(meta)
    assert out["map_hash"].tolist() == [1, 5]
    assert out["y"].tolist() == [C.NONE_ID] * 2


def test_copied_lots_share_a_family_and_a_split(labeled_frame):
    meta = pd.DataFrame(
        {
            "lot": ["a", "b", "c", "d", "e"],
            "map_hash": [1, 1, 2, 3, 3],
            "n_fail": [50, 50, 50, 2, 2],
            "n_pass": [500] * 5,
        }
    )
    fam = data.lot_families(meta)
    assert fam["a"] == fam["b"] != fam["c"]
    assert fam["d"] != fam["e"]  # near-empty maps can match by chance

    number = labeled_frame["lot"].str[3:].astype(int)
    df = labeled_frame.assign(family=number // 2)
    split = data.split_by_lot(df)
    assert df.assign(s=split).groupby("family")["s"].nunique().max() == 1

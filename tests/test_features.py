import numpy as np
import pytest

from wafer import features as F


def feats(m):
    return dict(zip(F.FEATURE_NAMES, F.wafer_features(m), strict=True))


def test_thirteen_regions_cover_the_wafer():
    assert len(F.REGION_NAMES) == 13
    assert set(np.unique(F.region_index(40, 40))) == set(range(13))


def test_edge_ring_and_centre_land_in_their_regions(edge_ring, center_blob):
    ring, centre = feats(edge_ring), feats(center_blob)
    assert min(ring[f"density_edge_{s}"] for s in F.SECTORS) > 0.8
    assert ring["density_center"] == 0 and centre["density_center"] == 1
    assert all(centre[f"density_edge_{s}"] == 0 for s in F.SECTORS)
    assert centre["cluster_solidity"] > ring["cluster_solidity"]


def test_east_sector_points_right(wafer):
    m = wafer.copy()
    m[8:12, 18:] *= 2
    d = feats(m)
    assert d["density_edge_E"] > 0 and d["density_edge_W"] == 0


def test_line_is_eccentric_and_full_disc_is_not(wafer):
    line = wafer.copy()
    line[10, 3:17] = 2
    assert feats(line)["cluster_eccentricity"] > 0.98
    full = feats(wafer * 2)
    assert full["cluster_eccentricity"] < 0.1 and full["cluster_area"] == 1
    assert full["cluster_major_axis"] == pytest.approx(2, abs=0.1)


def test_radon_conserves_mass_and_projects_onto_the_right_axis():
    img = np.zeros((1, 64, 64), np.uint8)
    img[0, 20:30, 40:48] = 2  # 80 dies, column centre 44, row centre 25
    sino = (F.radon_matrix() @ (img == 2).reshape(1, -1).T.astype(np.float32)).reshape(20, 64)
    np.testing.assert_allclose(sino.sum(1), 80, rtol=1e-4)
    centre = (sino * (np.arange(64) + 0.5)).sum(1) / 80
    assert centre[0] == pytest.approx(32 + (44 - 32) / np.sqrt(2), abs=0.01)  # 0 deg: x
    assert centre[10] == pytest.approx(32 + (25 - 32) / np.sqrt(2), abs=0.01)  # 90 deg: y


def test_clean_and_empty_maps_give_finite_features(wafer):
    for m in (wafer, np.zeros((5, 5), np.uint8)):
        assert np.isfinite(F.wafer_features(m)).all()


def test_batched_regions_match_single():
    import pandas as pd

    rng = np.random.default_rng(1)
    maps = [rng.integers(0, 3, s, dtype=np.uint8) for s in [(8, 9), (12, 7), (8, 9)]]
    flat = np.concatenate([m.ravel() for m in maps])
    meta = pd.DataFrame({"offset": [0, 72, 156], "h": [8, 12, 8], "w": [9, 7, 9]})
    got = F.all_region_densities(meta, flat, chunk=2)
    for g, m in zip(got, maps, strict=True):
        np.testing.assert_allclose(g, F.region_densities(m[None])[0])

"""Engineered features that a yield engineer would recognise.

13 region densities, 40 Radon-profile values and the geometry of the largest cluster
of failing dies. Positions are scaled so the wafer is a unit circle on any die grid.
"""

from functools import lru_cache

import numpy as np
import pandas as pd
from scipy import ndimage, sparse
from scipy.spatial import ConvexHull

from wafer import config as C
from wafer import data

RING_EDGES = [0.0, 0.2, 0.4, 0.6, 0.75, 0.88]
SECTORS = ["E", "SE", "S", "SW", "W", "NW", "N", "NE"]
REGION_NAMES = ["density_center"] + [f"density_ring{i}" for i in range(1, 5)]
REGION_NAMES += [f"density_edge_{s}" for s in SECTORS]
N_ANGLES, N_RADON = 20, 20
RADON_NAMES = [f"radon_mean_{i}" for i in range(N_RADON)] + [
    f"radon_std_{i}" for i in range(N_RADON)
]
CLUSTER_NAMES = [
    "cluster_area",
    "cluster_share_of_fails",
    "cluster_major_axis",
    "cluster_minor_axis",
    "cluster_eccentricity",
    "cluster_solidity",
    "cluster_radius",
    "cluster_count",
]
FEATURE_NAMES = ["fail_rate", *REGION_NAMES, *RADON_NAMES, *CLUSTER_NAMES]


@lru_cache(maxsize=1024)
def region_index(h, w):
    """Region 0-12 of every die position: centre, four rings, eight edge sectors."""
    y = (np.arange(h) + 0.5) / h * 2 - 1
    x = (np.arange(w) + 0.5) / w * 2 - 1
    yy, xx = np.meshgrid(y, x, indexing="ij")
    ring = np.digitize(np.hypot(yy, xx), RING_EDGES) - 1
    sector = np.floor(np.arctan2(yy, xx) / (np.pi / 4) + 0.5).astype(int) % 8
    return np.where(ring < 5, ring, 5 + sector)


def region_densities(maps):
    """Failing share of dies in each region for a stack (n, h, w) of equal-size maps."""
    n, h, w = maps.shape
    onehot = np.eye(13, dtype=np.float32)[region_index(h, w).ravel()]
    flat = maps.reshape(n, -1)
    fails = (flat == 2).astype(np.float32) @ onehot
    dies = (flat > 0).astype(np.float32) @ onehot
    return np.divide(fails, dies, out=np.zeros_like(fails), where=dies > 0)


@lru_cache(maxsize=1)
def radon_matrix(size=C.SMALL_SIZE):
    """Sparse projector: (N_ANGLES * size) line sums of a size x size image."""
    c = (np.arange(size) + 0.5) - size / 2
    yy, xx = np.meshgrid(c, c, indexing="ij")
    rows, cols, vals = [], [], []
    for a, theta in enumerate(np.arange(N_ANGLES) * np.pi / N_ANGLES):
        t = (xx * np.cos(theta) + yy * np.sin(theta)).ravel() / np.sqrt(2) + size / 2 - 0.5
        lo = np.floor(t).astype(int)
        for bin_, weight in ((lo, 1 - (t - lo)), (lo + 1, t - lo)):
            ok = (bin_ >= 0) & (bin_ < size)
            rows.append(a * size + bin_[ok])
            cols.append(np.flatnonzero(ok))
            vals.append(weight[ok])
    shape = (N_ANGLES * size, size * size)
    coo = (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols)))
    return sparse.csr_matrix(coo, shape=shape, dtype=np.float32)


def radon_features(maps64):
    """Mean and spread over angles of the fail-die projection, at N_RADON offsets."""
    n, size, _ = maps64.shape
    fails = (maps64 == 2).reshape(n, -1).T.astype(np.float32)
    sino = (radon_matrix(size) @ fails).T.reshape(n, N_ANGLES, size) / size
    at = np.linspace(0, size - 1, N_RADON)
    lo = np.minimum(at.astype(int), size - 2)
    frac = (at - lo).astype(np.float32)
    prof = [sino.mean(1), sino.std(1)]
    return np.hstack([p[:, lo] * (1 - frac) + p[:, lo + 1] * frac for p in prof])


def cluster_features(m):
    """Geometry of the largest 8-connected group of failing dies on one map."""
    fail = m == 2
    n_fail = int(fail.sum())
    if n_fail == 0:
        return np.zeros(len(CLUSTER_NAMES), np.float32)
    lab, count = ndimage.label(fail, structure=np.ones((3, 3), int))
    sizes = np.bincount(lab.ravel())[1:]
    ys, xs = np.nonzero(lab == sizes.argmax() + 1)
    h, w = m.shape
    dy, dx = 2 / h, 2 / w  # die size when the wafer radius is 1
    y, x = (ys + 0.5) * dy - 1, (xs + 0.5) * dx - 1
    cov = np.cov(np.vstack([x, y]), bias=True) if len(x) > 1 else np.zeros((2, 2))
    cov = cov + np.diag([dx**2, dy**2]) / 12  # a die has width, not just a centre
    minor, major = 4 * np.sqrt(np.linalg.eigvalsh(cov))
    corners = np.concatenate(
        [np.column_stack([x + i * dx / 2, y + j * dy / 2]) for i in (-1, 1) for j in (-1, 1)]
    )
    hull = ConvexHull(corners).volume  # `volume` is the area in 2-D
    return np.array(
        [
            len(x) / max(int((m > 0).sum()), 1),
            len(x) / n_fail,
            major,
            minor,
            np.sqrt(max(0.0, 1 - (minor / major) ** 2)),
            len(x) * dx * dy / hull,
            np.hypot(x.mean(), y.mean()),
            count,
        ],
        np.float32,
    )


def wafer_features(m):
    """All features for one wafer map, in FEATURE_NAMES order."""
    m = np.asarray(m, np.uint8)
    dies = max(int((m > 0).sum()), 1)
    return np.concatenate(
        [
            [(m == 2).sum() / dies],
            region_densities(m[None])[0],
            radon_features(data.resize_nearest(m, C.SMALL_SIZE)[None])[0],
            cluster_features(m),
        ]
    ).astype(np.float32)


def all_region_densities(meta, flat, chunk=20_000):
    """Region densities for every wafer, read in file order and grouped by map size."""
    out = np.zeros((len(meta), 13), np.float32)
    off, h, w = (meta[c].to_numpy() for c in ("offset", "h", "w"))
    for start in range(0, len(meta), chunk):
        idx = np.arange(start, min(start + chunk, len(meta)))
        base = off[idx[0]]
        block = np.asarray(flat[base : off[idx[-1]] + h[idx[-1]] * w[idx[-1]]])
        shape_id = h[idx] * 100_000 + w[idx]
        for s in np.unique(shape_id):
            rows = idx[shape_id == s]
            a, b = h[rows[0]], w[rows[0]]
            stack = np.stack([block[o - base : o - base + a * b] for o in off[rows]])
            out[rows] = region_densities(stack.reshape(-1, a, b))
    return out


def _cluster_chunk(df):
    flat = data.open_maps(data.LABELED_BIN)
    return np.stack([cluster_features(data.get_map(flat, r)) for r in df.itertuples(index=False)])


def build_labeled_features(df, n_jobs=5):
    from joblib import Parallel, delayed

    flat = data.open_maps(data.LABELED_BIN)
    small = np.load(C.PROCESSED / data.SMALL_NPY, mmap_mode="r")
    cols = df[["offset", "h", "w"]]
    clusters = Parallel(n_jobs=n_jobs)(
        delayed(_cluster_chunk)(cols.iloc[i : i + 4000]) for i in range(0, len(df), 4000)
    )
    radon = [radon_features(small[i : i + 2000]) for i in range(0, len(df), 2000)]
    x = np.hstack(
        [
            df[["fail_rate"]].to_numpy(np.float32),
            all_region_densities(df, flat),
            np.vstack(radon),
            np.vstack(clusters),
        ]
    )
    return pd.DataFrame(x, columns=FEATURE_NAMES)


def main():
    meta = data.load_meta()
    dens = all_region_densities(meta, data.open_maps())
    pd.DataFrame(dens, columns=REGION_NAMES).to_parquet(C.PROCESSED / "regions_all.parquet")
    print("region densities:", dens.shape)
    x = build_labeled_features(data.load_labeled())
    x.to_parquet(C.PROCESSED / "features_labeled.parquet")
    print("labelled features:", x.shape, "NaN cells:", int(x.isna().sum().sum()))


if __name__ == "__main__":
    main()

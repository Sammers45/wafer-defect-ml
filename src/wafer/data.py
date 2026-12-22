"""Download WM-811K, clean it, check its quality, split it by lot and cache arrays.

The raw file is a 2 GB pickle written by Python 2 pandas. Two problems follow:
unpickling can run arbitrary code, and loading it normally needs far more RAM than
a laptop has. `convert_pickle` handles both. It only resolves an allow-list of
names, and it writes each wafer map to a flat binary file as it is read.
"""

import argparse
import hashlib
import json
import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd

from wafer import config as C

MAPS_BIN = "maps_all.bin"  # every map, row-major uint8, concatenated
META = "meta.parquet"  # one row per wafer, `offset` points into MAPS_BIN
LABELED_BIN = "maps_labeled.bin"
LABELED_META = "labeled.parquet"
SMALL_NPY = "maps_64.npy"


# ---------------------------------------------------------------- raw pickle
class _Inert:
    """Stands in for pandas containers: holds state, runs nothing."""

    def __init__(self, *args, **kwargs):
        self.args = args

    def __setstate__(self, state):
        self.state = state


def _make_array_stub(sink):
    class ArrayStub:
        __slots__ = ("value",)

        def __setstate__(self, state):
            _, shape, dtype, fortran, raw = state
            if dtype.kind == "O":
                self.value = (shape, raw)
                return
            raw = raw.encode("latin1") if isinstance(raw, str) else raw
            if dtype.kind in "US" and 0 not in shape:
                self.value = str(np.frombuffer(raw, dtype=dtype)[0])
            elif dtype == np.uint8 and len(shape) == 2 and 0 not in shape:
                m = np.frombuffer(raw, np.uint8).reshape(shape, order="F" if fortran else "C")
                self.value = sink(m)
            else:
                self.value = np.frombuffer(raw, dtype=dtype).reshape(
                    shape, order="F" if fortran else "C"
                )

    return ArrayStub


def _scalar(dtype, raw):
    if dtype.kind == "O":
        return raw
    raw = raw.encode("latin1") if isinstance(raw, str) else raw
    return np.frombuffer(raw, dtype=dtype)[0].item()


class WaferUnpickler(pickle.Unpickler):
    """Unpickler that refuses every global the known file does not need."""

    def __init__(self, file, sink):
        super().__init__(file, encoding="latin1")
        self._stub = _make_array_stub(sink)

    def find_class(self, module, name):
        if (module, name) in {
            ("numpy.core.multiarray", "_reconstruct"),
            ("numpy._core.multiarray", "_reconstruct"),
        }:
            return lambda *a: self._stub()
        if module in {"numpy.core.multiarray", "numpy._core.multiarray"} and name == "scalar":
            return _scalar
        if (module, name) == ("numpy", "ndarray"):
            return np.ndarray
        if (module, name) == ("numpy", "dtype"):
            return np.dtype
        if module in {"__builtin__", "builtins"} and name == "slice":
            return slice
        if module.startswith("pandas.") and name in {
            "DataFrame",
            "BlockManager",
            "_new_Index",
            "Index",
            "RangeIndex",
        }:
            return _Inert
        raise pickle.UnpicklingError(f"refusing to load {module}.{name}")


def _map_record(m, offset):
    counts = np.bincount(m.ravel(), minlength=3)
    digest = hashlib.blake2b(m.tobytes() + repr(m.shape).encode(), digest_size=8).digest()
    return (
        offset,
        m.shape[0],
        m.shape[1],
        int(counts[1]),
        int(counts[2]),
        int(counts[3:].sum()),
        int.from_bytes(digest, "little", signed=True),
    )


def convert_pickle(pkl_path, out_dir):
    """Stream the pickle into MAPS_BIN + META and return the metadata frame."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    offset = 0
    with open(out_dir / MAPS_BIN, "wb", buffering=1 << 22) as out:

        def sink(m):
            nonlocal offset
            rec = _map_record(m, offset)
            out.write(m.tobytes())
            offset += m.size
            return rec

        with open(pkl_path, "rb", buffering=1 << 22) as f:
            frame = WaferUnpickler(f, sink).load()

    _, blocks, _, _ = frame.state["_data"].state
    float_block = next(b.value for b in blocks if isinstance(b.value, np.ndarray))
    (_, n), cells = next(b.value for b in blocks if isinstance(b.value, tuple))

    def text(cell):
        v = cell.value if hasattr(cell, "value") else cell
        return v if isinstance(v, str) else ""

    recs = [c.value if isinstance(c.value, tuple) else (-1, 0, 0, 0, 0, 0, 0) for c in cells[:n]]
    meta = pd.DataFrame(
        recs, columns=["offset", "h", "w", "n_pass", "n_fail", "n_bad_values", "map_hash"]
    )
    meta.insert(0, "wafer_id", np.arange(n))
    meta["die_size"] = float_block[0].astype(np.int64)
    meta["wafer_index"] = float_block[1].astype(np.int64)
    meta["lot"] = cells[n : 2 * n]
    meta["lot_index"] = [int(re.sub(r"\D", "", s)) for s in meta["lot"]]
    meta["orig_split"] = pd.Categorical([text(c) for c in cells[2 * n : 3 * n]])
    meta["label"] = pd.Categorical([text(c) for c in cells[3 * n : 4 * n]])
    meta["n_dies"] = meta["n_pass"] + meta["n_fail"]
    meta["fail_rate"] = meta["n_fail"] / meta["n_dies"].where(meta["n_dies"] > 0)
    meta.to_parquet(out_dir / META)
    return meta


def load_meta():
    return pd.read_parquet(C.PROCESSED / META)


def load_labeled():
    return pd.read_parquet(C.PROCESSED / LABELED_META)


def open_maps(name=MAPS_BIN):
    return np.memmap(C.PROCESSED / name, dtype=np.uint8, mode="r")


def get_map(flat, row):
    return np.asarray(flat[row.offset : row.offset + row.h * row.w]).reshape(row.h, row.w)


# ------------------------------------------------------------------ quality
def quality_checks(meta):
    """Counts for the data-quality report. Reads metadata only."""
    labeled = meta["label"] != ""
    lots = meta.groupby("lot", sort=False)
    sizes = meta["h"].astype(str) + "x" + meta["w"].astype(str)
    lot_sizes = sizes.groupby(meta["lot"], sort=False).nunique()
    mixed = lot_sizes.index[lot_sizes > 1]
    lot_n = lots.size()
    empty = meta["n_dies"] == 0
    tiny = ~empty & (meta["n_dies"] < C.TINY_DIES)
    lab = meta[labeled]
    dup_lab = lab.duplicated("map_hash", keep="first")
    conflict = lab.groupby("map_hash")["label"].nunique()
    conflict = lab["map_hash"].isin(conflict.index[conflict > 1])
    return {
        "wafers_total": len(meta),
        "wafers_labeled": int(labeled.sum()),
        "wafers_unlabeled": int((~labeled).sum()),
        "lots_total": int(meta["lot"].nunique()),
        "lots_labeled": int(lab["lot"].nunique()),
        "class_counts": {c: int((meta["label"] == c).sum()) for c in C.CLASSES},
        "empty_maps": int(empty.sum()),
        "tiny_maps": int(tiny.sum()),
        "tiny_maps_labeled": int((tiny & labeled).sum()),
        "maps_with_values_outside_0_1_2": int((meta["n_bad_values"] > 0).sum()),
        "distinct_map_sizes": int(sizes.nunique()),
        "die_count_disagrees_with_dieSize": int((meta["n_dies"] != meta["die_size"]).sum()),
        "duplicate_lot_and_wafer_index": int(meta.duplicated(["lot", "wafer_index"]).sum()),
        "duplicate_maps_all": int(meta.duplicated("map_hash").sum()),
        "duplicate_maps_labeled": int(dup_lab.sum()),
        "duplicate_maps_labeled_conflicting_labels": int(conflict.sum()),
        "duplicate_maps_labeled_across_lots": int(
            (lab.groupby("map_hash")["lot"].transform("nunique") > 1).sum()
        ),
        "lots_with_mixed_sizes": len(mixed),
        "wafers_in_mixed_size_lots": int(meta["lot"].isin(mixed).sum()),
        "lots_not_25_wafers": int((lot_n != 25).sum()),
        "wafers_in_lots_not_25": int(lot_n[lot_n != 25].sum()),
        "wafer_index_outside_1_25": int((~meta["wafer_index"].between(1, 25)).sum()),
        "orig_split_counts": {
            k or "(blank)": int(v) for k, v in meta["orig_split"].value_counts().items()
        },
    }


# ------------------------------------------------------------------- splits
def clean_labeled(meta):
    """Labelled wafers fit for supervised work.

    Drops empty and tiny maps, maps whose exact copies carry different labels, and
    all but the first copy of an identical map (copies could sit in two splits).
    """
    df = meta[(meta["label"] != "") & (meta["n_dies"] >= C.TINY_DIES)]
    n_labels = df.groupby("map_hash")["label"].transform(lambda s: s.astype(str).nunique())
    df = df[n_labels == 1].drop_duplicates("map_hash", keep="first").copy()
    df["y"] = df["label"].astype(str).map({c: i for i, c in enumerate(C.CLASSES)}).astype(np.int8)
    return df.reset_index(drop=True)


def lot_families(meta, min_dies=20):
    """Map each lot to a family of lots that share at least one identical map.

    Some lots are copies of another lot under a new name. Splitting by lot name alone
    would let near-copies cross splits. Maps with fewer than `min_dies` failing or
    passing dies are ignored, since those can match by chance.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    lots = pd.Index(meta["lot"].unique())
    real = meta[(meta["n_fail"] >= min_dies) & (meta["n_pass"] >= min_dies)]
    real = real[real.duplicated("map_hash", keep=False)]
    lot_id = lots.get_indexer(real["lot"])
    map_id = pd.factorize(real["map_hash"])[0] + len(lots)
    n = len(lots) + real["map_hash"].nunique()
    graph = coo_matrix((np.ones(len(real)), (lot_id, map_id)), shape=(n, n))
    return pd.Series(connected_components(graph, directed=False)[1][: len(lots)], index=lots)


def split_by_lot(df, seed=C.SEED):
    """Assign 70/15/15 train/val/test so that no lot (or lot family) is in two splits.

    StratifiedGroupKFold makes 20 folds of whole lots with similar class mix;
    3 folds become test, 3 validation and 14 train.
    """
    from sklearn.model_selection import StratifiedGroupKFold

    groups = df["family"] if "family" in df else df["lot"]
    fold = np.empty(len(df), dtype=np.int8)
    cv = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=seed)
    for k, (_, idx) in enumerate(cv.split(df, df["y"], groups)):
        fold[idx] = k
    return np.select([fold < 3, fold < 6], ["test", "val"], "train")


# ------------------------------------------------------------------- resize
def nearest_index(n_in, n_out):
    """Source index for each output pixel (pixel centres, nearest neighbour)."""
    return np.minimum(((np.arange(n_out) + 0.5) * n_in / n_out).astype(np.int64), n_in - 1)


def resize_nearest(m, size):
    """Resize without inventing values: the output only contains values in `m`."""
    m = np.asarray(m)
    return m[np.ix_(nearest_index(m.shape[0], size), nearest_index(m.shape[1], size))]


def cache_labeled(meta, out_dir=C.PROCESSED):
    """Write labelled maps contiguously at native size, plus the 64x64 array.

    224x224 inputs are not written: they would take 8 GB and are produced on the
    GPU from the native maps by the same nearest-neighbour index.
    """
    src = np.memmap(out_dir / MAPS_BIN, dtype=np.uint8, mode="r")
    df = clean_labeled(meta)
    families = lot_families(meta[meta["lot"].isin(set(df["lot"]))])
    df["family"] = df["lot"].map(families)
    df["split"] = split_by_lot(df)
    offsets, pos = np.empty(len(df), np.int64), 0
    small = np.lib.format.open_memmap(
        out_dir / SMALL_NPY, "w+", np.uint8, (len(df), C.SMALL_SIZE, C.SMALL_SIZE)
    )
    with open(out_dir / LABELED_BIN, "wb", buffering=1 << 22) as out:
        for i, row in enumerate(df[["offset", "h", "w"]].itertuples(index=False)):
            m = get_map(src, row)
            out.write(m.tobytes())
            offsets[i], pos = pos, pos + m.size
            small[i] = resize_nearest(m, C.SMALL_SIZE)
    small.flush()
    df["offset"] = offsets
    df.to_parquet(out_dir / LABELED_META)
    return df


# ---------------------------------------------------------------------- cli
def download():
    import os

    os.environ.setdefault("KAGGLEHUB_CACHE", str(C.RAW / "kagglehub"))
    found = list(C.RAW.rglob("LSWMD.pkl"))
    if found:
        return found[0]
    import kagglehub

    return Path(kagglehub.dataset_download(C.KAGGLE_DATASET)) / "LSWMD.pkl"


def save_json(obj, name):
    C.METRICS.mkdir(parents=True, exist_ok=True)
    (C.METRICS / name).write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--step", choices=["convert", "split", "all"], default="all")
    step = p.parse_args().step
    if step in ("convert", "all"):
        meta = convert_pickle(download(), C.PROCESSED)
        q = quality_checks(meta)
        save_json(q, "data_quality.json")
        print(json.dumps(q, indent=2))
        print(meta[["h", "w", "n_dies", "fail_rate"]].describe().round(3).to_string())
    if step in ("split", "all"):
        df = cache_labeled(load_meta())
        table = pd.crosstab(df["label"].astype(str), df["split"])[["train", "val", "test"]]
        table.loc["total"] = table.sum()
        lots = df.groupby("split")["lot"].nunique()
        save_json(
            {
                "counts": table.to_dict(),
                "lots": lots.to_dict(),
                "families": int(df["family"].nunique()),
                "largest_family_lots": int(df.groupby("family")["lot"].nunique().max()),
                "lots_in_multi_lot_families": int(
                    df.groupby("family")["lot"]
                    .transform("nunique")
                    .gt(1)
                    .groupby(df["lot"])
                    .any()
                    .sum()
                ),
                "wafers_used": len(df),
                "wafers_dropped": int((load_meta()["label"] != "").sum() - len(df)),
            },
            "splits.json",
        )
        print(table.to_string())
        print("lots per split:", lots.to_dict())


if __name__ == "__main__":
    main()

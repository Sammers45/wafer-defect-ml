"""Figures and tables for reports/eda.md and notebooks/01_eda.ipynb."""

import numpy as np
import pandas as pd

from wafer import config as C
from wafer import data

BLUE, GREY, INK = "#257de0", "#c2c2c2", "#191919"


def _plt():
    import matplotlib.pyplot as plt

    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 9})
    return plt


def label_mix_by_lot_order(meta, bins=10):
    """How labelling changes along the lot order: labelled share and share of 'none'."""
    lots = np.sort(meta["lot_index"].unique())
    decile = np.minimum(np.searchsorted(lots, meta["lot_index"]) * bins // len(lots), bins - 1)
    g = pd.DataFrame(
        {
            "tenth of lots": decile + 1,
            "labelled": meta["label"] != "",
            "none": meta["label"] == "none",
            "fail_rate": meta["fail_rate"],
        }
    ).groupby("tenth of lots")
    out = g.agg(
        wafers=("labelled", "size"),
        labelled=("labelled", "sum"),
        none=("none", "sum"),
        mean_fail_rate=("fail_rate", "mean"),
    )
    out["labelled share"] = out["labelled"] / out["wafers"]
    out["'none' share of labels"] = out["none"] / out["labelled"]
    return out


def fail_rate_by_class(meta):
    lab = meta[meta["label"] != ""]
    q = lab.groupby(lab["label"].astype(str))["fail_rate"].quantile([0.25, 0.5, 0.75]).unstack()
    return q.reindex(C.CLASSES)


def plot_examples(per_class=4, seed=C.SEED):
    from matplotlib.colors import ListedColormap

    plt = _plt()
    df, flat = data.load_labeled(), data.open_maps(data.LABELED_BIN)
    cmap = ListedColormap(["#ffffff", "#cfd8dc", "#dc3c3d"])
    fig, axes = plt.subplots(per_class, len(C.CLASSES), figsize=(13, 1.55 * per_class))
    for j, c in enumerate(C.CLASSES):
        pick = df[(df["label"] == c) & (df["split"] == "train")].sample(
            per_class, random_state=seed
        )
        for i, row in enumerate(pick.itertuples(index=False)):
            axes[i, j].imshow(data.get_map(flat, row), cmap=cmap, vmin=0, vmax=2, aspect="auto")
            axes[i, j].axis("off")
        axes[0, j].set_title(c)
    fig.tight_layout()
    return fig


def plot_class_counts(meta):
    plt = _plt()
    n = meta["label"].astype(str).value_counts().reindex(C.CLASSES).sort_values()
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.barh(n.index, n, color=BLUE, height=0.6)
    ax.set_xscale("log")
    for i, v in enumerate(n):
        ax.text(v * 1.08, i, f"{v:,} ({v / n.sum():.2%})", va="center", color=INK, fontsize=8)
    ax.set(xlabel="Labelled wafers (log scale)", xlim=(80, 2e6))
    ax.set_title("Labelled wafers per class", loc="left")
    fig.tight_layout()
    return fig


def plot_label_order(meta):
    plt = _plt()
    t = label_mix_by_lot_order(meta)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3), sharex=True)
    for ax, col in zip(axes, ("labelled share", "'none' share of labels"), strict=True):
        ax.bar(t.index, t[col], color=BLUE, width=0.7)
        ax.set(ylim=(0, 1), xlabel="Tenth of lots, in lot-index order", xticks=t.index)
        ax.set_title(col[0].upper() + col[1:] if col[0] != "'" else col, loc="left")
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    fig.tight_layout()
    return fig


def save_all(meta):
    plt = _plt()
    C.FIGURES.mkdir(parents=True, exist_ok=True)
    for name, fig in {
        "examples": plot_examples(),
        "class_counts": plot_class_counts(meta),
        "label_order": plot_label_order(meta),
    }.items():
        fig.savefig(C.FIGURES / f"{name}.png", dpi=120)
        plt.close(fig)

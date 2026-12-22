"""Yield excursion monitoring: EWMA chart on lots and Isolation Forest on wafers.

WM-811K has no timestamps. Lot index stands in for production order throughout.
"""

import argparse
import json

import numpy as np
import pandas as pd

from wafer import config as C
from wafer import data
from wafer.tracking import setup

LAMBDA, WIDTH = 0.2, 3.0
CONTAMINATION = 0.05  # share of wafers Isolation Forest may call unusual, set in advance
WELL_LABELED = 0.9  # a lot counts as fully labelled above this share of labelled wafers


def lot_table(meta):
    """One row per lot in lot-index order."""
    lots = meta.groupby("lot_index").agg(
        lot=("lot", "first"),
        wafers=("wafer_id", "size"),
        fail_rate=("fail_rate", "mean"),
        labeled_share=("label", lambda s: (s != "").mean()),
    )
    return lots.sort_index().reset_index()


def ewma_chart(x, lam=LAMBDA, width=WIDTH, center=None, sigma=None):
    """EWMA statistic with exact time-varying limits. `flag` marks points above the UCL.

    Sigma defaults to the standard deviation between lots, so ordinary product-to-product
    differences count as normal variation.
    """
    x = np.asarray(x, float)
    center = x.mean() if center is None else center
    sigma = x.std(ddof=1) if sigma is None else sigma
    z, prev = np.empty(len(x)), center
    for i, v in enumerate(x):
        prev = lam * v + (1 - lam) * prev
        z[i] = prev
    t = np.arange(1, len(x) + 1)
    half = width * sigma * np.sqrt(lam / (2 - lam) * (1 - (1 - lam) ** (2 * t)))
    return pd.DataFrame(
        {
            "ewma": z,
            "lcl": np.maximum(center - half, 0),
            "ucl": center + half,
            "flag": z > center + half,
        }
    )


def moving_range_sigma(x):
    return float(np.abs(np.diff(x)).mean() / 1.128)


def isolation_forest(features, contamination=CONTAMINATION, seed=C.SEED):
    """Anomaly score per wafer (higher is stranger) and the flag at `contamination`."""
    from sklearn.ensemble import IsolationForest

    model = IsolationForest(n_estimators=200, max_samples=1024, random_state=seed).fit(features)
    score = -np.concatenate(
        [model.score_samples(features[i : i + 50_000]) for i in range(0, len(features), 50_000)]
    )
    return score, score > np.quantile(score, 1 - contamination)


def flag_lots_from_wafers(lot_index, wafer_flag, width=WIDTH):
    """Lots with more flagged wafers than a 3-sigma p-chart allows for their size."""
    g = pd.DataFrame({"lot_index": lot_index, "f": wafer_flag}).groupby("lot_index")["f"]
    p, n, share = np.mean(wafer_flag), g.size(), g.mean()
    return share > p + width * np.sqrt(p * (1 - p) / n)


def precision_vs_labels(flagged, labels, subset=None):
    """Share of flagged labelled wafers with a real defect label, against the base rate."""
    keep = labels != ""
    if subset is not None:
        keep &= subset
    flagged, defect = flagged[keep], (labels[keep] != "none")
    hit = int((flagged & defect).sum())
    n = int(flagged.sum())
    base = float(defect.mean()) if len(defect) else float("nan")
    prec = hit / n if n else float("nan")
    return {
        "labeled_wafers": int(keep.sum()),
        "flagged_labeled": n,
        "flagged_with_defect": hit,
        "precision": prec,
        "base_rate": base,
        "lift": prec / base if base else float("nan"),
        "recall_of_defects": hit / max(int(defect.sum()), 1),
    }


def run():
    meta = data.load_meta()
    regions = pd.read_parquet(C.PROCESSED / "regions_all.parquet")
    lots = lot_table(meta)
    chart = ewma_chart(lots["fail_rate"])
    lots = pd.concat([lots, chart.rename(columns={"flag": "ewma_flag"})], axis=1)

    x = np.column_stack([meta["fail_rate"].to_numpy(np.float32), regions.to_numpy(np.float32)])
    score, wafer_flag = isolation_forest(x)
    forest_lots = flag_lots_from_wafers(meta["lot_index"], wafer_flag)
    lots["forest_flag"] = lots["lot_index"].map(forest_lots)

    in_lots = {
        k: meta["lot_index"].map(lots.set_index("lot_index")[k]).to_numpy(bool)
        for k in ("ewma_flag", "forest_flag")
    }
    labels = meta["label"].astype(str).to_numpy()
    full = meta["lot_index"].map(lots.set_index("lot_index")["labeled_share"]) >= WELL_LABELED
    flags = {
        "ewma_lots": in_lots["ewma_flag"],
        "forest_lots": in_lots["forest_flag"],
        "forest_wafers": wafer_flag,
    }
    fr = lots["fail_rate"].to_numpy()
    either = lots["ewma_flag"] | lots["forest_flag"]
    out = {
        "lots": len(lots),
        "wafers": len(meta),
        "lots_flagged_ewma": int(lots["ewma_flag"].sum()),
        "lots_flagged_forest": int(lots["forest_flag"].sum()),
        "lots_flagged_both": int((lots["ewma_flag"] & lots["forest_flag"]).sum()),
        "lots_flagged_either": int(either.sum()),
        "wafers_flagged_forest": int(wafer_flag.sum()),
        "lot_fail_rate_mean": float(fr.mean()),
        "lot_fail_rate_sd": float(fr.std(ddof=1)),
        "lot_fail_rate_lag1_autocorrelation": float(np.corrcoef(fr[:-1], fr[1:])[0, 1]),
        "moving_range_sigma": moving_range_sigma(fr),
        "lots_flagged_ewma_if_moving_range_sigma": int(
            ewma_chart(fr, sigma=moving_range_sigma(fr))["flag"].sum()
        ),
        "well_labeled_lots": int((lots["labeled_share"] >= WELL_LABELED).sum()),
        "precision_all_labeled": {k: precision_vs_labels(v, labels) for k, v in flags.items()},
        "precision_well_labeled_lots": {
            k: precision_vs_labels(v, labels, full.to_numpy()) for k, v in flags.items()
        },
    }
    return lots, score, wafer_flag, out


def plot(lots, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(lots["lot_index"], lots["ewma"], lw=0.6, color="#257de0", label="EWMA of lot fail rate")
    ax.plot(lots["lot_index"], lots["ucl"], lw=1.2, color="#dc3c3d", label="Upper 3-sigma limit")
    f = lots[lots["ewma_flag"]]
    ax.scatter(f["lot_index"], f["ewma"], s=5, color="#dc3c3d", label="Flagged lots", zorder=3)
    ax.set(xlabel="Lot index (stand-in for production order)", ylabel="Fail rate")
    ax.set_title("EWMA control chart on lot mean fail rate", loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncols=3, loc="upper left")
    ax.set_ylim(0, f["ewma"].max() * 1.2 if len(f) else None)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args()
    lots, score, wafer_flag, out = run()
    lots.to_parquet(C.PROCESSED / "lots.parquet")
    pd.DataFrame({"score": score, "flag": wafer_flag}).to_parquet(
        C.PROCESSED / "forest_wafers.parquet"
    )
    C.FIGURES.mkdir(parents=True, exist_ok=True)
    plot(lots, C.FIGURES / "ewma.png")
    mlflow = setup()
    with mlflow.start_run(run_name="excursion-monitoring") as run_:
        mlflow.set_tags({"stage": "monitoring"})
        mlflow.log_params(
            {"ewma_lambda": LAMBDA, "ewma_width": WIDTH, "forest_contamination": CONTAMINATION}
        )
        flat = pd.json_normalize(out, sep=".").iloc[0]
        mlflow.log_metrics({k: float(v) for k, v in flat.items() if np.isfinite(v)})
        mlflow.log_artifact(str(C.FIGURES / "ewma.png"))
        out["run_id"] = run_.info.run_id
        mlflow.log_dict(out, "excursions.json")
    data.save_json(out, "excursions.json")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

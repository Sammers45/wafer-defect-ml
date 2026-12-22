"""Compare the last 20% of lots ("new production") with the lots before them.

Three signals are scored with the population stability index (PSI): wafer fail rate,
wafer size and the classes the champion predicts. PSI above the threshold on any signal
asks for retraining. Lot index stands in for time.
"""

import json

import numpy as np
import pandas as pd

from wafer import config as C
from wafer import data, metrics
from wafer.tracking import setup

PSI_THRESHOLD = 0.2  # usual rule of thumb for a significant shift
SAMPLE = 20_000  # wafers per window sent through the model


def psi(ref_counts, new_counts):
    p = np.asarray(ref_counts, float) + 0.5
    q = np.asarray(new_counts, float) + 0.5
    p, q = p / p.sum(), q / q.sum()
    return float(((q - p) * np.log(q / p)).sum())


def binned(ref, new, bins=10):
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1))[1:-1])
    return [
        np.bincount(np.searchsorted(edges, v, "right"), minlength=len(edges) + 1)
        for v in (ref, new)
    ]


def split_windows(lot_index, fraction=C.NEW_PRODUCTION_FRACTION):
    """True for wafers in the last `fraction` of lots by index."""
    lots = np.unique(lot_index)
    return np.asarray(lot_index) >= lots[int(np.ceil(len(lots) * (1 - fraction)))]


def null_psi(values, lots, bins=10, repeats=50, seed=C.SEED):
    """99th percentile of PSI between random 80/20 splits of lots: what no drift looks like."""
    rng = np.random.default_rng(seed)
    lot_id = np.unique(lots, return_inverse=True)[1]
    out = []
    for _ in range(repeats):
        new = (rng.random(lot_id.max() + 1) < C.NEW_PRODUCTION_FRACTION)[lot_id]
        out.append(psi(*binned(values[~new], values[new], bins)))
    return float(np.quantile(out, 0.99))


def drift_scores(ref, new):
    """`ref` and `new` are frames with fail_rate, n_dies and pred."""
    from scipy.stats import ks_2samp

    k = len(C.CLASSES)
    return {
        "fail_rate_psi": psi(*binned(ref["fail_rate"], new["fail_rate"])),
        "fail_rate_ks": float(ks_2samp(ref["fail_rate"], new["fail_rate"]).statistic),
        "wafer_size_psi": psi(*binned(ref["n_dies"], new["n_dies"])),
        "wafer_size_ks": float(ks_2samp(ref["n_dies"], new["n_dies"]).statistic),
        "predicted_class_psi": psi(
            np.bincount(ref["pred"], minlength=k), np.bincount(new["pred"], minlength=k)
        ),
    }


def predict_wafers(model, meta):
    import torch

    from wafer.models import WaferBatches, predict_proba

    device = "cuda" if torch.cuda.is_available() else "cpu"
    flat = data.open_maps()
    rows = list(meta[["offset", "h", "w"]].itertuples(index=False))
    pixels = np.concatenate([flat[r.offset : r.offset + r.h * r.w] for r in rows])
    size = (meta["h"] * meta["w"]).to_numpy()
    offset = np.r_[0, np.cumsum(size)[:-1]]
    batches = WaferBatches(pixels, offset, meta["h"], meta["w"], device)
    return predict_proba(model.to(device), batches, np.arange(len(meta))).argmax(1)


def run(model):
    meta = data.load_meta()
    labeled = data.load_labeled()
    meta["new"] = split_windows(meta["lot_index"])
    # The champion has seen the training lots, so its predictions there would flatter it.
    unseen = meta[~meta["lot"].isin(set(labeled.loc[labeled["split"] == "train", "lot"]))]
    sample = unseen.groupby("new").sample(SAMPLE, random_state=C.SEED).sort_values("offset")
    sample = sample.assign(pred=predict_wafers(model, sample))

    full = drift_scores(*(meta[meta["new"] == n].assign(pred=0) for n in (False, True)))
    scores = {k: v for k, v in full.items() if k != "predicted_class_psi"}
    scores["predicted_class_psi"] = drift_scores(
        *(sample[sample["new"] == n] for n in (False, True))
    )["predicted_class_psi"]
    lots = meta["lot_index"].to_numpy()
    nulls = {
        "fail_rate_psi": null_psi(meta["fail_rate"].to_numpy(), lots),
        "wafer_size_psi": null_psi(meta["n_dies"].to_numpy(), lots),
        "predicted_class_psi": null_classes(sample),
    }

    held = labeled[labeled["split"] != "train"].copy()
    held["new"] = split_windows(meta["lot_index"])[held["wafer_id"]]
    held["pred"] = predict_wafers(model, meta.iloc[held["wafer_id"]])
    quality = {}
    for name, n in (("reference", False), ("new", True)):
        h = held[held["new"] == n]
        s = metrics.summarize(metrics.confusion(h["y"], h["pred"]))
        quality[name] = {
            "wafers": len(h),
            "none_share_of_labels": float((h["y"] == C.NONE_ID).mean()),
            "macro_f1": float(s["macro_f1"]),
            "recall": {  # None where a class has no labelled wafers in this window
                c: float(r) if np.isfinite(r) else None
                for c, r in zip(C.CLASSES, s["recall"], strict=True)
            },
        }
    mix = {
        name: {
            c: float((sample.loc[sample["new"] == n, "pred"] == i).mean())
            for i, c in enumerate(C.CLASSES)
        }
        for name, n in (("reference", False), ("new", True))
    }
    triggered = [k for k in nulls if scores[k] > PSI_THRESHOLD]
    return {
        "reference_lots": int(meta.loc[~meta["new"], "lot"].nunique()),
        "new_lots": int(meta.loc[meta["new"], "lot"].nunique()),
        "reference_wafers": int((~meta["new"]).sum()),
        "new_wafers": int(meta["new"].sum()),
        "wafers_predicted_per_window": SAMPLE,
        "mean_fail_rate": {
            "reference": float(meta.loc[~meta["new"], "fail_rate"].mean()),
            "new": float(meta.loc[meta["new"], "fail_rate"].mean()),
        },
        "median_dies": {
            "reference": float(meta.loc[~meta["new"], "n_dies"].median()),
            "new": float(meta.loc[meta["new"], "n_dies"].median()),
        },
        "threshold_psi": PSI_THRESHOLD,
        "scores": scores,
        "no_drift_99th_percentile": nulls,
        "signals_over_threshold": triggered,
        "retrain": bool(triggered),
        "predicted_mix": mix,
        "held_out_quality": quality,
    }


def null_classes(sample, repeats=50, seed=C.SEED):
    rng = np.random.default_rng(seed)
    lot_id = np.unique(sample["lot_index"], return_inverse=True)[1]
    pred, k, out = sample["pred"].to_numpy(), len(C.CLASSES), []
    for _ in range(repeats):
        new = (rng.random(lot_id.max() + 1) < 0.5)[lot_id]
        out.append(psi(*(np.bincount(pred[m], minlength=k) for m in (~new, new))))
    return float(np.quantile(out, 0.99))


def main():
    from wafer.evaluate import load_checkpoint

    model = load_checkpoint(C.CHAMPION_DIR / "model.pt")
    champion = json.loads((C.CHAMPION_DIR / "meta.json").read_text())
    out = run(model)
    out["model_version"], out["model_run_id"] = champion["version"], champion["run_id"]
    mlflow = setup()
    with mlflow.start_run(run_name="drift-last-20pct-lots") as r:
        mlflow.set_tags({"stage": "drift", "retrain": str(out["retrain"])})
        mlflow.log_params({"psi_threshold": PSI_THRESHOLD, "model_version": champion["version"]})
        mlflow.log_metrics(out["scores"])
        out["run_id"] = r.info.run_id
        mlflow.log_dict(out, "drift_report.json")
    data.save_json(out, "drift.json")
    print(json.dumps(out, indent=2))
    print(pd.DataFrame(out["predicted_mix"]).round(3).to_string())


if __name__ == "__main__":
    main()

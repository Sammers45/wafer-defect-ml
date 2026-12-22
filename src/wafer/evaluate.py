"""Choose the champion on validation, score the test set once, register, write results.

python -m wafer.evaluate            # full run; refuses to score the test set twice
python -m wafer.evaluate --report   # rebuild reports/results.md from saved metrics
"""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from wafer import config as C
from wafer import data, metrics
from wafer.tracking import setup

FAMILIES = ["xgboost", "small_cnn", "resnet18"]
NAMES = {"xgboost": "XGBoost, engineered features", "small_cnn": "Small CNN (64x64)"}
NAMES["resnet18"] = "ResNet-18, ImageNet weights (224x224)"
METHODS = {
    "none": "No correction",
    "sqrt": "Class weights, 1/sqrt(frequency)",
    "balanced": "Class weights, 1/frequency",
    "weighted": "Class-weighted cross-entropy",
    "focal": "Focal loss, gamma 2",
    "oversample": "Oversampling rare classes",
}
TEST_JSON = C.METRICS / "test.json"


def training_runs(mlflow):
    """Latest finished training run for every (family, imbalance) pair."""
    runs = mlflow.search_runs(
        experiment_names=[C.EXPERIMENT],
        filter_string="tags.stage = 'train' and attributes.status = 'FINISHED'",
        order_by=["attributes.start_time DESC"],
    )
    return runs.drop_duplicates(["tags.family", "tags.imbalance"]).reset_index(drop=True)


def load_run_model(mlflow, run_id, family):
    root = Path(mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path="weights"))
    if family == "xgboost":
        import xgboost as xgb

        model = xgb.XGBClassifier()
        model.load_model(root / "model.ubj")
        return model
    return load_checkpoint(root / "model.pt")


def load_checkpoint(path):
    import torch

    from wafer.models import build_model

    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(ckpt["model"], pretrained=False)
    model.load_state_dict(ckpt["state"])
    return model.eval()


def test_probabilities(model, family, df, idx):
    if family == "xgboost":
        x = pd.read_parquet(C.PROCESSED / "features_labeled.parquet")
        return model.predict_proba(x.iloc[idx])
    import torch

    from wafer.models import predict_proba
    from wafer.train import load_batches

    device = "cuda" if torch.cuda.is_available() else "cpu"
    return predict_proba(model.to(device), load_batches(df, device), idx)


def grad_cam_figure(model, df, idx, y, proba, path, seed=C.SEED):
    """For every class: two correct and two wrong test wafers, each map beside its heat map."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    from wafer import models

    model = model.cpu()
    flat = data.open_maps(data.LABELED_BIN)
    pred = proba.argmax(1)
    rng = np.random.default_rng(seed)
    dies = ListedColormap(["#ffffff", "#cfd8dc", "#b3261e"])
    fig, axes = plt.subplots(len(C.CLASSES), 8, figsize=(17, 2.25 * len(C.CLASSES)))
    for ax in axes.flat:
        ax.axis("off")
    for k, name in enumerate(C.CLASSES):
        groups = (("correct", 0, (y == k) & (pred == k)), ("wrong", 4, (y == k) & (pred != k)))
        picks = []
        for kind, start, pool in groups:
            found = np.flatnonzero(pool)
            chosen = rng.choice(found, min(2, len(found)), replace=False)
            picks += [(start + 2 * i, j) for i, j in enumerate(chosen)]
            if not len(found):
                axes[k, start].set_title(f"{name}: no {kind} wafers", fontsize=8)
        for col, j in picks:
            m = data.get_map(flat, df.iloc[idx[j]])
            x = models.to_input(m, model.input_size)
            cam = models.grad_cam(model, x)
            shown = data.resize_nearest(m, model.input_size)
            axes[k, col].imshow(shown, cmap=dies, vmin=0, vmax=2, interpolation="nearest")
            axes[k, col].set_title(
                f"{name}, called {C.CLASSES[pred[j]]} ({proba[j].max():.2f})", fontsize=8
            )
            axes[k, col + 1].imshow(shown, cmap="Greys", vmin=0, vmax=3)
            axes[k, col + 1].imshow(cam, cmap="inferno", alpha=0.6, vmin=0, vmax=1)
            axes[k, col + 1].set_title("Grad-CAM", fontsize=8)
    fig.suptitle("Left half: correct predictions. Right half: wrong predictions.", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.99))
    fig.savefig(path, dpi=110)
    plt.close(fig)


def register(mlflow, model, row, summary):
    """Register the champion, point the alias at it, and export a bundle for serving."""
    import torch

    run_id, family = row["run_id"], row["tags.family"]
    root = mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path="weights")
    client = mlflow.MlflowClient()
    try:
        client.create_registered_model(C.REGISTERED_MODEL)
    except mlflow.exceptions.MlflowException:
        pass  # already there
    version = client.create_model_version(
        C.REGISTERED_MODEL, source=f"runs:/{run_id}/weights", run_id=run_id
    ).version
    client.set_registered_model_alias(C.REGISTERED_MODEL, "champion", version)
    C.CHAMPION_DIR.mkdir(parents=True, exist_ok=True)
    ckpt = torch.load(Path(root) / "model.pt", weights_only=True)
    torch.save(ckpt, C.CHAMPION_DIR / "model.pt")
    meta = {
        "name": C.REGISTERED_MODEL,
        "alias": "champion",
        "version": str(version),
        "run_id": run_id,
        "family": family,
        "imbalance": row["tags.imbalance"],
        "input_size": model.input_size,
        "classes": C.CLASSES,
        **summary,
    }
    (C.CHAMPION_DIR / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def evaluate():
    if TEST_JSON.exists():
        raise SystemExit(
            f"{TEST_JSON} exists: the test set has been scored. Use --report to rebuild tables. "
            "Delete the file only if the splits or models have been rebuilt from scratch."
        )
    mlflow = setup()
    runs = training_runs(mlflow)
    val = "metrics.val_macro_f1"
    finalists = runs.loc[runs.groupby("tags.family")[val].idxmax()]
    champion = finalists.loc[finalists[val].idxmax()]
    if champion["tags.family"] == "xgboost":
        raise SystemExit("XGBoost won on validation; serving and Grad-CAM expect a CNN.")
    print("Chosen on validation:", champion["tags.mlflow.runName"], round(champion[val], 4))

    df = data.load_labeled()
    idx = np.flatnonzero(df["split"] == "test")
    y = df["y"].to_numpy(int)[idx]
    preds, probas = {}, {}
    for _, row in finalists.iterrows():
        fam = row["tags.family"]
        model = load_run_model(mlflow, row["run_id"], fam)
        probas[fam] = test_probabilities(model, fam, df, idx)
        preds[fam] = probas[fam].argmax(1)
        if row["run_id"] == champion["run_id"]:
            champion_model = model
    boots = metrics.bootstrap_by_lot(y, preds, df["lot"].to_numpy()[idx])

    C.FIGURES.mkdir(parents=True, exist_ok=True)
    from wafer.train import plot_confusion

    out = {
        "scored_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "test_wafers": len(idx),
        "test_lots": int(df["lot"].iloc[idx].nunique()),
        "bootstrap_resamples": 1000,
        "champion_family": champion["tags.family"],
        "support": {c: int((y == i).sum()) for i, c in enumerate(C.CLASSES)},
        "models": {},
    }
    for _, row in finalists.iterrows():
        fam = row["tags.family"]
        cm = metrics.confusion(y, preds[fam])
        s, b = metrics.summarize(cm), boots[fam]
        entry = {"train_run_id": row["run_id"], "imbalance": row["tags.imbalance"]}
        for k in ("macro_f1", "accuracy", "rare_recall"):
            entry[k] = float(s[k])
            entry[f"{k}_ci"] = metrics.ci95(b[k]).tolist()
        for k in ("recall", "precision", "f1"):
            entry[k] = dict(zip(C.CLASSES, s[k].tolist(), strict=True))
            ci = metrics.ci95(b[k]).T.tolist()
            entry[f"{k}_ci"] = dict(zip(C.CLASSES, ci, strict=True))
        entry["confusion"] = cm.tolist()
        fig = C.FIGURES / f"test_confusion_{fam}.png"
        plot_confusion(cm, f"Test: {NAMES[fam]}", fig)
        with mlflow.start_run(run_name=f"test-{fam}") as run:
            mlflow.set_tags(
                {"stage": "test", "family": fam, "imbalance": row["tags.imbalance"]}
                | {"train_run_id": row["run_id"]}
            )
            lo, hi = entry["macro_f1_ci"]
            mlflow.log_metrics(metrics.flat_metrics(cm, "test"))
            mlflow.log_metrics({"test_macro_f1_ci_low": lo, "test_macro_f1_ci_high": hi})
            mlflow.log_artifact(str(fig))
            entry["test_run_id"] = run.info.run_id
        out["models"][fam] = entry
    best_f1 = boots[champion["tags.family"]]["macro_f1"]
    out["champion_minus"] = {
        f: metrics.ci95(best_f1 - boots[f]["macro_f1"]).tolist()
        for f in preds
        if f != champion["tags.family"]
    }
    data.save_json(out, TEST_JSON.name)

    fam = champion["tags.family"]
    pd.DataFrame(
        {"row": idx, "y": y, "pred": preds[fam], "confidence": probas[fam].max(1)}
    ).to_parquet(C.PROCESSED / "test_predictions.parquet")
    grad_cam_figure(champion_model, df, idx, y, probas[fam], C.FIGURES / "gradcam.png")
    t = out["models"][fam]
    summary = {k: t[k] for k in ("macro_f1", "macro_f1_ci")} | {"test_run_id": t["test_run_id"]}
    meta = register(mlflow, champion_model, champion, {"test": summary})
    data.save_json(meta, "champion.json")
    save_ablation(runs)
    write_results()


def save_ablation(runs):
    rows = []
    for _, r in runs.iterrows():
        rows.append(
            {
                "family": r["tags.family"],
                "imbalance": r["tags.imbalance"],
                "run_id": r["run_id"],
                "train_minutes": r["metrics.train_seconds"] / 60,
                **{k: r[f"metrics.val_{k}"] for k in ("macro_f1", "accuracy", "rare_recall")},
                **{f"recall_{c}": r[f"metrics.val_recall_{c}"] for c in C.RARE_CLASSES},
                **{f"precision_{c}": r[f"metrics.val_precision_{c}"] for c in C.RARE_CLASSES},
            }
        )
    rows.sort(key=lambda r: (FAMILIES.index(r["family"]), -r["macro_f1"]))
    data.save_json(rows, "ablation.json")


def read(name):
    return json.loads((C.METRICS / name).read_text(encoding="utf-8"))


def interval(ci):
    return f"{ci[0]:.3f} to {ci[1]:.3f}"


def ablation_table():
    lines = [
        "| Model | Imbalance method | Val macro-F1 | Val rare-class recall | "
        + " | ".join(C.RARE_CLASSES)
        + " | Train min | Run ID |",
        "|---|---|---|---|" + "---|" * (len(C.RARE_CLASSES) + 2),
    ]
    for r in read("ablation.json"):
        rec = " | ".join(f"{r[f'recall_{c}']:.3f}" for c in C.RARE_CLASSES)
        lines.append(
            f"| {NAMES[r['family']]} | {METHODS[r['imbalance']]} | {r['macro_f1']:.3f} | "
            f"{r['rare_recall']:.3f} | {rec} | {r['train_minutes']:.1f} | `{r['run_id']}` |"
        )
    return "\n".join(lines)


def test_table():
    t = read("test.json")
    lines = [
        "| Model | Imbalance method | Test macro-F1 | 95% CI | Rare-class recall | 95% CI | "
        "Accuracy | Test run ID |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for fam in FAMILIES:
        m = t["models"][fam]
        mark = " **(champion)**" if fam == t["champion_family"] else ""
        lines.append(
            f"| {NAMES[fam]}{mark} | {METHODS[m['imbalance']]} | {m['macro_f1']:.3f} | "
            f"{interval(m['macro_f1_ci'])} | {m['rare_recall']:.3f} | "
            f"{interval(m['rare_recall_ci'])} | {m['accuracy']:.3f} | `{m['test_run_id']}` |"
        )
    return "\n".join(lines)


def class_table(fam):
    t = read("test.json")
    m = t["models"][fam]
    lines = ["| Class | Test wafers | Recall | 95% CI | Precision | 95% CI | F1 |"]
    lines.append("|---|---|---|---|---|---|---|")
    for c in C.CLASSES:
        lines.append(
            f"| {c} | {t['support'][c]:,} | {m['recall'][c]:.3f} | {interval(m['recall_ci'][c])} | "
            f"{m['precision'][c]:.3f} | {interval(m['precision_ci'][c])} | {m['f1'][c]:.3f} |"
        )
    return "\n".join(lines)


def write_results():
    t = read("test.json")
    diffs = "\n".join(
        f"- Champion minus {NAMES[f]}: {interval(ci)}" for f, ci in t["champion_minus"].items()
    )
    per_class = "\n\n".join(f"### {NAMES[f]}\n\n{class_table(f)}" for f in FAMILIES)
    text = f"""# Results

Generated by `python -m wafer.evaluate`. Do not edit by hand.

## Ablation (validation set)

Every model choice was made on this table. Rare-class recall is the mean recall over
{", ".join(C.RARE_CLASSES)}, each under 1% of labelled wafers. The four columns after it are
recall per rare class.

{ablation_table()}

All CNN runs use the same random 90-degree rotations and flips, so rows within a CNN family
differ only in how imbalance is handled. Class weights and oversampling both use
1/sqrt(frequency).

## Test set, scored once

{t["test_wafers"]:,} wafers from {t["test_lots"]:,} lots. The best run of each family on
validation was scored one time ({t["scored_at"]}). Intervals resample whole lots,
{t["bootstrap_resamples"]:,} times.

{test_table()}

95% intervals for the paired macro-F1 difference on the same resamples:

{diffs}

## Per class on test

{per_class}

## Confusion matrix, champion

![Confusion matrix](figures/test_confusion_{t["champion_family"]}.png)

## Grad-CAM

Up to two randomly drawn correct and two randomly drawn wrong wafers per class.

![Grad-CAM](figures/gradcam.png)
"""
    (C.REPORTS / "results.md").write_text(text, encoding="utf-8")
    print(text)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--report", action="store_true")
    write_results() if p.parse_args().report else evaluate()


if __name__ == "__main__":
    main()

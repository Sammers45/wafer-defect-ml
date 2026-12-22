"""Train one model and log it to MLflow. Model choice uses validation data only.

python -m wafer.train --model xgboost --imbalance balanced
python -m wafer.train --model small_cnn --imbalance oversample --epochs 10
python -m wafer.train --plan          # every run in the ablation table
"""

import argparse
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from wafer import config as C
from wafer import data, metrics
from wafer.tracking import setup

IMBALANCE = ["none", "weighted", "focal", "oversample"]
SMALL_EPOCHS, LARGE_EPOCHS = 10, 3
PLAN = (
    [("xgboost", "none", 0), ("xgboost", "sqrt", 0), ("xgboost", "balanced", 0)]
    + [("small_cnn", m, SMALL_EPOCHS) for m in IMBALANCE]
    + [("resnet18", m, LARGE_EPOCHS) for m in ("weighted", "focal", "oversample")]
)


def class_weights(y, power):
    """(1 / class frequency) ** power, scaled so the average training wafer weighs 1."""
    counts = np.bincount(y, minlength=len(C.CLASSES))
    w = (1.0 / np.maximum(counts, 1)) ** power
    return w * len(y) / (w * counts).sum()


def plot_confusion(cm, title, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    share = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(cm)):
        for j in range(len(cm)):
            if cm[i, j]:
                color = "white" if share[i, j] > 0.55 else "#333"
                ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", fontsize=8, color=color)
    ax.set_xticks(range(len(cm)), C.CLASSES, rotation=45, ha="right")
    ax.set_yticks(range(len(cm)), C.CLASSES)
    ax.set(xlabel="Predicted", ylabel="Labelled", title=title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def log_validation(mlflow, y, pred):
    cm = metrics.confusion(y, pred)
    mlflow.log_metrics(metrics.flat_metrics(cm, "val"))
    mlflow.log_dict({"classes": C.CLASSES, "matrix": cm.tolist()}, "val_confusion.json")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "val_confusion.png"
        plot_confusion(cm, "Validation: wafers by labelled and predicted class", path)
        mlflow.log_artifact(str(path))
    return metrics.summarize(cm)


# ------------------------------------------------------------------ xgboost
def train_xgboost(imbalance, seed=C.SEED):
    import xgboost as xgb

    power = {"none": 0.0, "sqrt": 0.5, "balanced": 1.0}[imbalance]
    df = data.load_labeled()
    x = pd.read_parquet(C.PROCESSED / "features_labeled.parquet")
    tr, va = (df["split"] == "train").to_numpy(), (df["split"] == "val").to_numpy()
    y = df["y"].to_numpy(int)
    params = dict(
        n_estimators=600,
        learning_rate=0.1,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        tree_method="hist",
        device="cuda",
        early_stopping_rounds=40,
        eval_metric="mlogloss",
        random_state=seed,
    )
    mlflow = setup()
    with mlflow.start_run(run_name=f"xgboost-{imbalance}") as run:
        mlflow.set_tags({"family": "xgboost", "imbalance": imbalance, "stage": "train"})
        mlflow.log_params({**params, "imbalance": imbalance, "weight_power": power})
        t0 = time.time()
        model = xgb.XGBClassifier(**params)
        w = class_weights(y[tr], power)
        model.fit(
            x[tr],
            y[tr],
            sample_weight=w[y[tr]],
            eval_set=[(x[va], y[va])],
            sample_weight_eval_set=[w[y[va]]],
            verbose=False,
        )
        s = log_validation(mlflow, y[va], model.predict(x[va]))
        mlflow.log_metrics({"train_seconds": time.time() - t0, "best_trees": model.best_iteration})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.ubj"
            model.save_model(path)
            mlflow.log_artifact(str(path), "weights")
        print(f"xgboost {imbalance}: val macro-F1 {s['macro_f1']:.4f}  run {run.info.run_id}")


# --------------------------------------------------------------------- cnns
def epoch_order(y, oversample, rng):
    """Wafer order for one epoch. Oversampling draws classes by 1/sqrt(frequency)."""
    if not oversample:
        return rng.permutation(len(y))
    p = class_weights(y, 0.5)[y]
    return rng.choice(len(y), size=len(y), replace=True, p=p / p.sum())


def load_batches(df, device):
    from wafer.models import WaferBatches

    return WaferBatches(data.open_maps(data.LABELED_BIN), df["offset"], df["h"], df["w"], device)


def train_cnn(name, imbalance, epochs, batch_size=None, seed=C.SEED):
    import torch
    import torch.nn.functional as F

    from wafer import models

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.benchmark = True
    large = name == "resnet18"
    batch_size = batch_size or (64 if large else 256)
    lr = 3e-4 if large else 2e-3

    df = data.load_labeled()
    y = df["y"].to_numpy(int)
    tr, va = (np.flatnonzero(df["split"] == s) for s in ("train", "val"))
    batches = load_batches(df, device)
    y_gpu = torch.as_tensor(y, device=device)
    model = models.build_model(name).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    steps = epochs * (len(tr) // batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.2)
    # Full precision on purpose: fp16 gave NaN losses and ran 3-4x slower on a GTX 1650 Ti.
    weight = None
    if imbalance == "weighted":
        weight = torch.as_tensor(class_weights(y[tr], 0.5), dtype=torch.float32, device=device)

    def loss_fn(logits, target):
        if imbalance == "focal":
            return models.focal_loss(logits, target)
        return F.cross_entropy(logits, target, weight=weight)

    mlflow = setup()
    with (
        mlflow.start_run(run_name=f"{name}-{imbalance}") as run,
        tempfile.TemporaryDirectory() as t,
    ):
        mlflow.set_tags({"family": name, "imbalance": imbalance, "stage": "train"})
        mlflow.log_params(
            dict(
                imbalance=imbalance,
                augment="rot90+flip",
                weight_power=0.5 if imbalance in ("weighted", "oversample") else 0,
                focal_gamma=2.0 if imbalance == "focal" else 0,
                epochs=epochs,
                batch_size=batch_size,
                lr=lr,
                input_size=model.input_size,
                seed=seed,
                parameters=sum(p.numel() for p in model.parameters()),
            )
        )
        best, path, t0 = -1.0, Path(t) / "model.pt", time.time()
        for epoch in range(epochs):
            model.train()
            order = tr[epoch_order(y[tr], imbalance == "oversample", rng)]
            total = torch.zeros((), device=device)
            n_steps = len(order) // batch_size
            for i in range(n_steps):
                idx = torch.as_tensor(order[i * batch_size : (i + 1) * batch_size], device=device)
                xb = batches.batch(idx, model.input_size, augment=True)
                loss = loss_fn(model(xb), y_gpu[idx])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
                sched.step()
                total += loss.detach()
            train_loss = float(total) / n_steps
            if not np.isfinite(train_loss):
                raise RuntimeError(f"training loss is {train_loss} at epoch {epoch}")
            pred = models.predict_proba(model, batches, va).argmax(1)
            f1 = float(metrics.summarize(metrics.confusion(y[va], pred))["macro_f1"])
            mlflow.log_metrics({"train_loss": train_loss, "epoch_val_macro_f1": f1}, step=epoch)
            print(
                f"{name} {imbalance} epoch {epoch + 1}/{epochs} loss {train_loss:.4f} "
                f"val macro-F1 {f1:.4f} ({time.time() - t0:.0f}s)",
                flush=True,
            )
            if f1 > best:
                best = f1
                state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
                torch.save({"model": name, "state": state, "epoch": epoch + 1}, path)
        model.load_state_dict(torch.load(path, weights_only=True)["state"])
        s = log_validation(mlflow, y[va], models.predict_proba(model, batches, va).argmax(1))
        mlflow.log_metric("train_seconds", time.time() - t0)
        mlflow.log_artifact(str(path), "weights")
        print(f"{name} {imbalance}: val macro-F1 {s['macro_f1']:.4f}  run {run.info.run_id}")


def train(model, imbalance, epochs):
    if model == "xgboost":
        train_xgboost(imbalance)
    else:
        train_cnn(
            model, imbalance, epochs or (LARGE_EPOCHS if model == "resnet18" else SMALL_EPOCHS)
        )


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", choices=["xgboost", "small_cnn", "resnet18"])
    p.add_argument("--imbalance", choices=[*IMBALANCE, "sqrt", "balanced"])
    p.add_argument("--epochs", type=int, default=0)
    p.add_argument("--plan", action="store_true", help="run the whole ablation")
    a = p.parse_args()
    if not a.plan and not (a.model and a.imbalance):
        p.error("give --model and --imbalance, or --plan")
    for job in PLAN if a.plan else [(a.model, a.imbalance, a.epochs)]:
        train(*job)


if __name__ == "__main__":
    main()

"""Paths and constants shared by every module."""

import os
from pathlib import Path

ROOT = Path(os.environ.get("WAFER_ROOT", Path(__file__).resolve().parents[2]))
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
METRICS = REPORTS / "metrics"  # small JSON files written by the scripts, committed
CHAMPION_DIR = Path(os.environ.get("WAFER_CHAMPION_DIR", ROOT / "models" / "champion"))
PREDICTION_LOG = Path(os.environ.get("WAFER_PREDICTION_LOG", ROOT / "logs" / "predictions.jsonl"))

KAGGLE_DATASET = "qingyi/wm811k-wafer-map"
MLFLOW_DB = ROOT / "mlruns" / "mlflow.db"
MLFLOW_URI = os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{MLFLOW_DB.as_posix()}")
EXPERIMENT = "wafer-defects"
REGISTERED_MODEL = "wafer-defect-classifier"

CLASSES = [
    "Center",
    "Donut",
    "Edge-Loc",
    "Edge-Ring",
    "Loc",
    "Near-full",
    "Random",
    "Scratch",
    "none",
]
NONE_ID = CLASSES.index("none")
# Labelled classes with under 1,000 wafers or under 1% of labelled wafers count as rare.
RARE_CLASSES = ["Donut", "Near-full", "Random", "Scratch"]

SEED = 42
TINY_DIES = 100  # maps with fewer dies than this are too coarse to show a pattern
SMALL_SIZE = 64
LARGE_SIZE = 224
NEW_PRODUCTION_FRACTION = 0.20

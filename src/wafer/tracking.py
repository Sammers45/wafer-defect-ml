"""One place that sets up MLflow, so every script logs to the same store."""

import os
import sqlite3
from contextlib import closing
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
import mlflow  # noqa: E402

from wafer import config as C  # noqa: E402


def _use_wal(uri):
    """Write-ahead logging: faster, and no journal file to delete after every write.

    On Windows a virus scanner holding that journal open breaks MLflow mid-run.
    """
    if uri.startswith("sqlite:///"):
        path = Path(uri.removeprefix("sqlite:///"))
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(path)) as con:
            con.execute("PRAGMA journal_mode=WAL")


def setup():
    _use_wal(C.MLFLOW_URI)
    mlflow.set_tracking_uri(C.MLFLOW_URI)
    if mlflow.get_experiment_by_name(C.EXPERIMENT) is None:
        mlflow.create_experiment(C.EXPERIMENT, artifact_location=(C.ROOT / "mlruns").as_uri())
    mlflow.set_experiment(C.EXPERIMENT)
    return mlflow

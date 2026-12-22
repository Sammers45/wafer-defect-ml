"""FastAPI service: POST /predict takes one wafer map and returns the defect pattern."""

import json
import logging
import time
import uuid
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from threading import Lock

import numpy as np
import torch
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field, field_validator

from wafer import config as C
from wafer.evaluate import load_checkpoint
from wafer.models import to_input

log = logging.getLogger("wafer.serve")
MAX_SIDE = 512


class WaferMap(BaseModel):
    wafer_map: list[list[int]] = Field(
        description="Rows of die values: 0 off the wafer, 1 pass, 2 fail."
    )

    @field_validator("wafer_map")
    @classmethod
    def check(cls, rows):
        if not rows or not rows[0] or len({len(r) for r in rows}) != 1:
            raise ValueError("wafer_map must be a non-empty rectangle")
        if max(len(rows), len(rows[0])) > MAX_SIDE:
            raise ValueError(f"wafer_map sides must be at most {MAX_SIDE}")
        if any(v not in (0, 1, 2) for r in rows for v in r):
            raise ValueError("die values must be 0, 1 or 2")
        if not any(v for r in rows for v in r):
            raise ValueError("wafer_map has no dies")
        return rows


class Prediction(BaseModel):
    prediction_id: str
    predicted_class: str
    probabilities: dict[str, float]
    model_version: str
    model_run_id: str
    warning: str | None = None


_write = Lock()


def log_prediction(record):
    C.PREDICTION_LOG.parent.mkdir(parents=True, exist_ok=True)
    with _write, open(C.PREDICTION_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


@asynccontextmanager
async def lifespan(app):
    app.state.model = app.state.meta = None
    if (C.CHAMPION_DIR / "model.pt").exists():
        app.state.model = load_checkpoint(C.CHAMPION_DIR / "model.pt")
        app.state.meta = json.loads((C.CHAMPION_DIR / "meta.json").read_text())
    else:
        log.warning("no champion model in %s; /predict will return 503", C.CHAMPION_DIR)
    yield


app = FastAPI(title="Wafer defect classifier", version="0.1.0", lifespan=lifespan)


@app.get("/health")
def health(request: Request):
    meta = request.app.state.meta
    return {"status": "ok" if meta else "no model", "model_version": meta and meta["version"]}


@app.post("/predict", response_model=Prediction)
def predict(body: WaferMap, request: Request):
    model, meta = request.app.state.model, request.app.state.meta
    if model is None:
        raise HTTPException(503, "no champion model is loaded")
    start = time.perf_counter()
    m = np.array(body.wafer_map, np.uint8)
    with torch.inference_mode():
        p = model(to_input(m, model.input_size)).softmax(1)[0].tolist()
    dies = int((m > 0).sum())
    out = Prediction(
        prediction_id=uuid.uuid4().hex,
        predicted_class=C.CLASSES[int(np.argmax(p))],
        probabilities=dict(zip(C.CLASSES, p, strict=True)),
        model_version=meta["version"],
        model_run_id=meta["run_id"],
        warning=f"only {dies} dies; the model was trained on maps with {C.TINY_DIES} or more"
        if dies < C.TINY_DIES
        else None,
    )
    log_prediction(
        {
            "time": datetime.now(UTC).isoformat(),
            **out.model_dump(),
            "shape": m.shape,
            "dies": dies,
            "fail_rate": float((m == 2).sum() / dies),
            "latency_ms": round((time.perf_counter() - start) * 1000, 2),
        }
    )
    return out

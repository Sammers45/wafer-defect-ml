import json

import pytest
import torch
from fastapi.testclient import TestClient

from wafer import config as C
from wafer import models, serve


@pytest.fixture
def client(tmp_path, monkeypatch):
    """An untrained network is enough to test the contract."""
    monkeypatch.setattr(C, "CHAMPION_DIR", tmp_path)
    monkeypatch.setattr(C, "PREDICTION_LOG", tmp_path / "log" / "predictions.jsonl")
    torch.save(
        {"model": "small_cnn", "state": models.SmallCNN().state_dict()}, tmp_path / "model.pt"
    )
    (tmp_path / "meta.json").write_text(json.dumps({"version": "7", "run_id": "abc"}))
    with TestClient(serve.app) as c:
        yield c


def test_predict_returns_class_probabilities_version_and_logs(client, edge_ring):
    r = client.post("/predict", json={"wafer_map": edge_ring.tolist()})
    assert r.status_code == 200
    body = r.json()
    assert set(body["probabilities"]) == set(C.CLASSES)
    assert sum(body["probabilities"].values()) == pytest.approx(1, abs=1e-4)
    assert body["predicted_class"] == max(body["probabilities"], key=body["probabilities"].get)
    assert body["model_version"] == "7"
    logged = [json.loads(x) for x in C.PREDICTION_LOG.read_text().splitlines()]
    assert [x["prediction_id"] for x in logged] == [body["prediction_id"]]


@pytest.mark.parametrize("bad", [[], [[]], [[1, 2], [1]], [[0, 3]], [[0, 0]], [[1] * 600]])
def test_bad_maps_are_rejected(client, bad):
    assert client.post("/predict", json={"wafer_map": bad}).status_code == 422


def test_small_map_gets_a_warning(client):
    r = client.post("/predict", json={"wafer_map": [[1, 2], [1, 1]]})
    assert "only 4 dies" in r.json()["warning"]


def test_without_a_model_the_service_says_so(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "CHAMPION_DIR", tmp_path / "missing")
    with TestClient(serve.app) as c:
        assert c.get("/health").json()["status"] == "no model"
        assert c.post("/predict", json={"wafer_map": [[1]]}).status_code == 503

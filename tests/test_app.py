"""The app must open every page without data, and say what is missing."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from wafer import config as C

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


@pytest.fixture
def empty_repo(tmp_path, monkeypatch):
    for name in ("CHAMPION_DIR", "PROCESSED", "METRICS"):
        monkeypatch.setattr(C, name, tmp_path / name)


def test_app_explains_missing_model(empty_repo):
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not at.exception
    assert "No champion model" in at.error[0].value

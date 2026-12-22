"""The app must open every page without data, and say what is missing."""

import io
from pathlib import Path

import numpy as np
import pandas as pd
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


def test_uploads_are_validated():
    source = APP.read_text(encoding="utf-8")
    start, end = source.index("def read_upload"), source.index("def enlarge")
    scope = {"io": io, "np": np, "pd": pd}
    exec(source[start:end], scope)  # the function alone, without running the page

    class File(io.BytesIO):
        name = "map.csv"

    assert scope["read_upload"](File(b"0,1\n2,1\n")).tolist() == [[0, 1], [2, 1]]
    for bad in (b"0,1\n7,1\n", b"0,0\n0,0\n", b"a,b\n1,2\n"):
        with pytest.raises(ValueError):
            scope["read_upload"](File(bad))

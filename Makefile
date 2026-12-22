PY ?= python

.PHONY: data train evaluate monitor drift report serve app test lint

data:      ## download, clean, check, split, cache, features
	$(PY) -m wafer.data
	$(PY) -m wafer.features

train:     ## every run in the ablation table
	$(PY) -m wafer.train --plan

evaluate:  ## pick on validation, score test once, register, monitor, report
	$(PY) -m wafer.evaluate
	$(PY) -m wafer.anomaly
	$(PY) -m wafer.drift
	$(PY) -m wafer.report

monitor:
	$(PY) -m wafer.anomaly

drift:
	$(PY) -m wafer.drift

report:
	$(PY) -m wafer.report

serve:
	$(PY) -m uvicorn wafer.serve:app --port 8000

app:
	$(PY) -m streamlit run app/streamlit_app.py

test:
	$(PY) -m pytest -q

lint:
	$(PY) -m ruff check .
	$(PY) -m ruff format --check .

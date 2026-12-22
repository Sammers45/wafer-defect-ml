# Wafer defect recognition and yield monitoring

[![CI](https://github.com/Sammers45/wafer-defect-ml/actions/workflows/ci.yml/badge.svg)](https://github.com/Sammers45/wafer-defect-ml/actions/workflows/ci.yml)

## Summary

This project classifies failure patterns on wafer maps from the public WM-811K dataset.
It also flags lots with unusual fail rates and checks new lots for drift.
An API and a small Streamlit tool let an engineer use the results.

## Results

The best run of each model family was chosen on validation data, then scored once on the test
set. Intervals come from 1,000 bootstrap resamples of whole lots. Rare classes are Donut,
Near-full, Random and Scratch, each under 1% of labelled wafers.

<!-- results:start -->
<!-- results:end -->

Champion model on the test set, by class:

<!-- per-class:start -->
<!-- per-class:end -->

Confusion matrices, Grad-CAM examples and per-class tables for the other models are in
[reports/results.md](reports/results.md).

## Ablations

Validation scores. Model choices used this table only.

<!-- ablation:start -->
<!-- ablation:end -->

All CNN runs use the same random 90-degree rotations and flips, so rows for one CNN differ only
in how class imbalance is handled.

## Excursion monitoring results

Two methods look for unusual lots. The first is an EWMA control chart with 3-sigma limits on
lot mean fail rate. The second is an Isolation Forest on each wafer's fail rate and 13 region
densities; a lot is flagged when it has more unusual wafers than its size explains.

Precision is the share of flagged, labelled wafers that carry a defect label.

<!-- excursions:start -->
<!-- excursions:end -->

For about half of the lot order, almost the only labelled wafers are defective ones. That makes
precision over all labelled wafers look better than it should. The "fully labelled lots"
columns use only lots where at least 90% of wafers are labelled, and are the fairer figures.

![EWMA chart](reports/figures/ewma.png)

### Drift

The last 20% of lots play the part of new production. Retraining is triggered when the
population stability index (PSI) of any signal passes the threshold.

<!-- drift:start -->
<!-- drift:end -->

## Data quality

<!-- quality:start -->
<!-- quality:end -->

The copied lots matter most. Some lots repeat another lot's maps under a different name, so a
split by lot name alone leaks near-copies into the test set. Here, lots that share a map stay in
the same split. Details are in [reports/data_quality.md](reports/data_quality.md).

## How to run

Python 3.11. Training needs an NVIDIA GPU with 4 GB of memory; the rest runs on a CPU.

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt && pip install --no-deps -e .

make data       # download from Kaggle, check, split, cache, build features
make train      # every run in the ablation table
make evaluate   # choose on validation, score test once, register, monitor, write reports
make serve      # API on http://localhost:8000
make app        # Streamlit tool on http://localhost:8501
make test
```

`make evaluate` refuses to score the test set a second time. After rebuilding the splits or
models, delete `reports/metrics/test.json` first.

With Docker, `docker compose up --build` starts the API and the app. Both read the model from
`models/champion`, which `make evaluate` creates.

```bash
curl -X POST localhost:8000/predict -H "Content-Type: application/json" \
     -d '{"wafer_map": [[0,1,1,0],[1,2,2,1],[1,2,1,1],[0,1,1,0]]}'
```

The response has the predicted class, all probabilities and the model version. Each prediction
is appended to `logs/predictions.jsonl`.

Experiments are tracked in `mlruns/mlflow.db`. To browse them:
`mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db`.

```
src/wafer/   data, features, models, train, evaluate, anomaly, drift, serve, report
app/         Streamlit tool
tests/       synthetic wafers only
reports/     generated reports, figures and the metric files behind every number here
```

## Limitations

- WM-811K is a public dataset. Nothing here has been tested on a production line.
- There are no timestamps. Lot index stands in for production order, so the control chart and
  the drift check show the method, not real process history.
- Labelling is uneven across lots, which affects precision and drift figures as described above.
- Near-full has very few test wafers, so its scores are uncertain.
- Each wafer has one label, although real wafers can show several patterns at once.
- Some labels are inconsistent: identical maps with different labels exist in the raw data.

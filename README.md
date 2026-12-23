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
| Model | Imbalance method | Test macro-F1 | 95% CI | Rare-class recall | 95% CI | Accuracy | Test run ID |
|---|---|---|---|---|---|---|---|
| XGBoost, engineered features | No correction | 0.873 | 0.857 to 0.887 | 0.817 | 0.773 to 0.852 | 0.975 | `702777d2723c4f1f9a5071b2e8e69392` |
| Small CNN (64x64) | No correction | 0.873 | 0.850 to 0.897 | 0.801 | 0.753 to 0.844 | 0.978 | `017f8950fbf9422caf2546ef38de7e4b` |
| ResNet-18, ImageNet weights (224x224) **(champion)** | Focal loss, gamma 2 | 0.916 | 0.900 to 0.927 | 0.893 | 0.852 to 0.924 | 0.981 | `1b5b952b4fac4ccf8f094e2cd811c8e8` |
<!-- results:end -->

<!-- findings:start -->
- The champion is ResNet-18, ImageNet weights (224x224) with focal loss, gamma 2. On the same test lots it beats Small CNN (64x64) by 0.024 to 0.060 macro-F1 (95% CI) and XGBoost, engineered features by 0.029 to 0.058 macro-F1 (95% CI).
- The small CNN (0.873) and XGBoost (0.873) score about the same on test, although the CNN led on validation.
- For the small CNN, class-weighted cross-entropy finds the most rare defects: validation rare-class recall goes from 0.850 to 0.927. It costs precision, and macro-F1 drops from 0.900 to 0.883. If a missed defect is worse than a false alarm, it may be the better choice.
<!-- findings:end -->

ResNet-18 trained for only 3 epochs and its validation score was still rising, so longer training
may help. It has no run without imbalance correction, so its lead cannot be credited to focal
loss.

Champion model on the test set, by class:

<!-- per-class:start -->
| Class | Test wafers | Recall | 95% CI | Precision | 95% CI | F1 |
|---|---|---|---|---|---|---|
| Center | 644 | 0.958 | 0.939 to 0.974 | 0.946 | 0.926 to 0.965 | 0.952 |
| Donut | 111 | 0.892 | 0.809 to 0.955 | 0.846 | 0.765 to 0.912 | 0.868 |
| Edge-Loc | 774 | 0.873 | 0.849 to 0.897 | 0.876 | 0.845 to 0.901 | 0.875 |
| Edge-Ring | 1,452 | 0.980 | 0.969 to 0.988 | 0.988 | 0.979 to 0.995 | 0.984 |
| Loc | 528 | 0.795 | 0.752 to 0.838 | 0.822 | 0.783 to 0.857 | 0.808 |
| Near-full | 18 | 0.944 | 0.833 to 1.000 | 1.000 | 1.000 to 1.000 | 0.971 |
| Random | 129 | 0.915 | 0.837 to 0.966 | 0.952 | 0.907 to 0.989 | 0.933 |
| Scratch | 178 | 0.820 | 0.749 to 0.875 | 0.896 | 0.846 to 0.940 | 0.856 |
| none | 20,821 | 0.993 | 0.991 to 0.994 | 0.991 | 0.990 to 0.992 | 0.992 |
<!-- per-class:end -->

Confusion matrices, Grad-CAM examples and per-class tables for the other models are in
[reports/results.md](reports/results.md).

## Ablations

Validation scores. Model choices used this table only.

<!-- ablation:start -->
| Model | Imbalance method | Val macro-F1 | Val rare-class recall | Donut | Near-full | Random | Scratch | Train min | Run ID |
|---|---|---|---|---|---|---|---|---|---|
| XGBoost, engineered features | No correction | 0.876 | 0.805 | 0.863 | 0.895 | 0.883 | 0.579 | 0.3 | `201fb28a2fcd40c1adc21be9fd6be1b7` |
| XGBoost, engineered features | Class weights, 1/sqrt(frequency) | 0.868 | 0.855 | 0.850 | 1.000 | 0.875 | 0.697 | 0.1 | `8c075d2b15cc4119b7243b293dfb638e` |
| XGBoost, engineered features | Class weights, 1/frequency | 0.817 | 0.906 | 0.887 | 1.000 | 0.945 | 0.792 | 0.2 | `b848eebc475e49afab6b3d8341621728` |
| Small CNN (64x64) | No correction | 0.900 | 0.850 | 0.925 | 1.000 | 0.836 | 0.640 | 11.4 | `359b45a6d2d0428299422e8fd95028ae` |
| Small CNN (64x64) | Focal loss, gamma 2 | 0.891 | 0.851 | 0.900 | 1.000 | 0.852 | 0.652 | 12.6 | `f32e79b11f8140a08619807c1c20d821` |
| Small CNN (64x64) | Oversampling rare classes | 0.884 | 0.908 | 0.938 | 0.947 | 0.961 | 0.787 | 11.4 | `d73ad524379d49fd846f1c5ae4b735ad` |
| Small CNN (64x64) | Class-weighted cross-entropy | 0.883 | 0.927 | 0.950 | 1.000 | 0.953 | 0.803 | 11.5 | `ef7f6e56d1e04ebfad9321c22a9e3c7e` |
| ResNet-18, ImageNet weights (224x224) | Focal loss, gamma 2 | 0.915 | 0.914 | 0.938 | 1.000 | 0.938 | 0.781 | 32.9 | `aa4f5482108e4ee2ac440899429ed8c2` |
| ResNet-18, ImageNet weights (224x224) | Oversampling rare classes | 0.902 | 0.929 | 0.938 | 0.947 | 0.945 | 0.888 | 33.4 | `cacdbc714f5742a286a40752b30a33ea` |
| ResNet-18, ImageNet weights (224x224) | Class-weighted cross-entropy | 0.874 | 0.947 | 0.950 | 1.000 | 0.969 | 0.871 | 32.9 | `97ee5132556143ada45a88537b816a79` |
<!-- ablation:end -->

All CNN runs use the same random 90-degree rotations and flips, so rows for one CNN differ only
in how class imbalance is handled.

## Excursion monitoring results

Two methods look for unusual lots. The first is an EWMA control chart with 3-sigma limits on
lot mean fail rate. The second is an Isolation Forest on each wafer's fail rate and 13 region
densities; a lot is flagged when it has more unusual wafers than its size explains.

Precision is the share of flagged, labelled wafers that carry a defect label.

<!-- excursions:start -->
| Flag | Flagged | Precision, all labelled | Base rate | Precision, fully labelled lots | Base rate | Defective wafers caught, fully labelled lots |
|---|---|---|---|---|---|---|
| EWMA, wafers in flagged lots | 2,493 lots | 69.0% | 14.8% | 50.0% | 11.0% | 4.1% |
| Isolation Forest, wafers in flagged lots | 3,948 lots | 92.2% | 14.8% | 88.4% | 11.0% | 25.5% |
| Isolation Forest, single wafers | 40,573 wafers | 97.2% | 14.8% | 96.4% | 11.0% | 29.0% |
<!-- excursions:end -->

For about half of the lot order, almost the only labelled wafers are defective ones. That makes
precision over all labelled wafers look better than it should. The "fully labelled lots"
columns use only lots where at least 90% of wafers are labelled, and are the fairer figures.

![EWMA chart](reports/figures/ewma.png)

### Drift

The last 20% of lots play the part of new production. Retraining is triggered when the
population stability index (PSI) of any signal passes the threshold.

<!-- drift:start -->
| Signal | PSI | 99th percentile without drift | Threshold | Over |
|---|---|---|---|---|
| Wafer fail rate | 0.528 | 0.002 | 0.2 | yes |
| Wafer size (dies per wafer) | 2.466 | 0.004 | 0.2 | yes |
| Predicted class mix | 0.049 | 0.003 | 0.2 | no |
<!-- drift:end -->

The check asks for retraining. The later lots have smaller wafer maps and higher fail rates, which
suggests a different product mix. The mix of predicted classes barely moves.

<!-- late-lots:start -->
On held-out labelled wafers, the champion's macro-F1 is 0.974 on the first 80% of lots and 0.855 on the last 20%.
<!-- late-lots:end -->
The late lots were labelled more completely, with far more "none" wafers and probably more
borderline cases, so this gap mixes drift with a change in labelling. Overall test scores hide
it.

## Data quality

<!-- quality:start -->
| Finding | Count | Handling |
|---|---|---|
| Unlabelled wafers | 638,507 | Kept for monitoring and drift, never used for training |
| Empty maps | 0 | None found |
| Tiny maps (under 100 dies) | 67 | 4 are labelled; those are dropped from supervised data |
| Die values other than 0, 1, 2 | 0 | None found |
| Die count differs from `dieSize` | 0 | None found |
| Distinct map sizes | 632 | Resized with nearest neighbour; features use positions scaled to a unit circle |
| Repeated lot name and wafer index | 0 | None found |
| Exact duplicate maps, all wafers | 114,858 | Kept for monitoring, since clean wafers can match by chance |
| Exact duplicate maps, labelled wafers | 3,252 | First copy kept |
| Labelled wafers whose exact copy has another label | 28 | All copies dropped, because the right label is unknown |
| Lots that share a non-trivial map with another lot | 2,131 | Grouped into families; a family never crosses splits (labelled lots only) |
| Lots with mixed map sizes | 126 | Kept (2,790 wafers); each wafer is resized on its own |
| Lots without exactly 25 wafers | 24,531 | Kept (267,407 wafers); lot averages use the wafers present |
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
is appended to `logs/predictions.jsonl`. Under Docker that file is in a named volume; read it with
`docker compose exec api cat logs/predictions.jsonl`.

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

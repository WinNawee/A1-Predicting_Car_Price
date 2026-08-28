# A1: Predicting Car Price — AT82.03 Machine Learning

Predicts a used car's `selling_price` from its listed specs (year, km driven,
fuel type, brand, etc.) and serves the trained model through a small
Dash web app, containerized with Docker.

## Repo structure

```
.
├── car_price_prediction.ipynb   # Task 1 (prep + modeling) & Task 2 (report)
├── README.md
└── app/                         # Task 3 (deployment)
    ├── Dockerfile
    ├── docker-compose.yaml
    └── code/
        ├── app.py
        ├── requirements.txt
        └── model/
            ├── car_price_model.pkl
            └── model_metadata.pkl
```

## Task 1 & 2 — Notebook

Open `car_price_prediction.ipynb`. Leakage-safe pipeline throughout:
dedup → train/test split → per-split cleaning → EDA (train only) →
preprocessing + model search inside 5-fold CV → single test-set evaluation
at the end.

Five candidates compared (LinearRegression, Ridge, Lasso, RandomForest,
GradientBoosting) — **GradientBoosting** wins on CV RMSE (log scale):

| Model | CV RMSE (log) |
|---|---|
| GradientBoosting | 0.2225 |
| RandomForest | 0.2353 |
| Ridge | 0.2699 |
| LinearRegression | 0.2699 |
| Lasso | 0.2699 |

Final model on the held-out test set: **R² = 0.924** (log scale), R² = 0.915
on the original price scale. Permutation importance ranks `year` (0.66) and
`max_power` (0.30) as by far the strongest drivers; the rest of the features
contribute comparatively little. Full discussion in the notebook's write-up
section.

## Task 3 — Running the app

### Option A — locally, no Docker

```
cd app/code
pip install -r requirements.txt
python app.py
```
Open `http://localhost:8050`.

### Option B — Docker

```
cd app
docker compose up -d
```
Open `http://localhost:8050`. Stop with `docker compose down`.

### Reproducing the model artifacts

`app/code/model/car_price_model.pkl` and `model_metadata.pkl` come from the
notebook's export cell (section 10). If you retrain, copy the new pickles
into that folder before rebuilding the Docker image.

**Note on environment pinning:** `requirements.txt` pins `numpy==2.0.2` to
match the training environment. The fitted estimators have a `random_state`
baked in, and numpy 2.x/1.x use incompatible internal pickle formats for
that — a mismatched numpy version fails at load time with
`... is not a known BitGenerator module`, not a normal import error. If you
retrain in a different environment, re-pin `numpy`/`pandas`/`scikit-learn`
to whatever `pip freeze` shows there.

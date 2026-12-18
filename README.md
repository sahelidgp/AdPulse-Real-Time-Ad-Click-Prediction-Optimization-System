# AdPulse — Real-Time Ad Click Prediction & Optimization System

An end-to-end **Click-Through Rate (CTR) prediction, probability calibration, low-latency serving, and drift monitoring system** built on real **Criteo Click Logs** (`criteo/CriteoClickLogs`).

---

## System Architecture

```mermaid
flowchart LR
    A["Criteo Click Logs (Parquet)"] --> B["Chronological Split (70 / 15 / 15)"]
    B --> C["Feature Engineering\nSigned log1p + Missingness Indicators\nFeatureHasher / OOF Target + Freq Encoding"]
    C --> D["Model Training & Tuning\nLogReg vs XGBoost vs Optuna LightGBM"]
    D --> E["Post-Hoc Calibration\nPlatt Scaling on Validation Split"]
    E --> F["MLflow Tracking + Artifacts\nbest_model.pkl & reference_stats.json"]
    F --> G["FastAPI Service (/predict, /predict/batch, /monitor, /feedback)"]
    F --> H["Streamlit Console (Benchmark, eCPM Optimizer, PSI Drift)"]
```

---

## Dataset & Problem Characteristics

- **Source:** Official `criteo/CriteoClickLogs` (`day=2015-02-15/part-00015`, chronological slice of `150,000` impressions in `data/criteo_sample.parquet`).
- **Features:** `39` raw features (`13` skewed integer counts + `26` high-cardinality hashed categorical IDs).
- **Class Imbalance:** `4,546` positive clicks out of `150,000` impressions (**`3.03%` base CTR**).
- **Missing Data:** Up to `43.84%` missing values in numerical features and `10.03%` overall missingness across all columns.
- **Chronological Split:** `105,000` training / `22,500` validation & calibration / `22,500` held-out test records (held-out test CTR: `2.90%`).

---

## Key Engineering Highlights

1. **High-Cardinality & Skewed Feature Pipeline (`src/features.py`):**
   - `CriteoNumericTransformer`: signed `log1p` transform (`sign(x) * log1p(|x|)`) + median imputation with explicit missingness indicators.
   - `CriteoHashTransformer`: fixed-width `FeatureHasher` (`512` dims) for sparse linear baselines on unseen categorical tokens.
   - `CriteoTreeFeaturePreprocessor`: combines out-of-fold cross-validated `TargetEncoder` (fitted strictly on `X_train`) and `log1p` frequency encoding, backed by O(1) dictionary lookups at single-impression inference time.
2. **Class Imbalance vs. Probability Calibration (`src/train.py`, `src/evaluate.py`):**
   - Demonstrates why naive class reweighting (`class_weight="balanced"`) inflates predicted CTR by `14.23x` (degrading Log Loss from `0.1236` to `0.5995` and ECE from `0.0018` to `0.3832`).
   - Applies post-hoc **Platt scaling** (`CalibratedClassifierCV(..., method="sigmoid")`) on the validation split to align predicted CTR with true click rates (`Calibration Ratio = 1.012`, `ECE = 0.0007`) for accurate **Expected eCPM (`Predicted CTR × Bid CPM`)** bidding.
3. **Low-Latency Serving & Optimization (`api/main.py`):**
   - Replaced per-column pandas Series slicing and multi-thread wakeup on single-row requests with O(1) dictionary lookups and single-thread LightGBM inference, cutting single-impression latency from `~835 ms` down to **`8.51 ms` p50** (`12.78 ms` p95) and **`2,204.8 req/s`** batch throughput.
4. **Drift & Delayed-Label Monitoring (`src/monitoring.py`, `dashboard/app.py`):**
   - Computes **Population Stability Index (PSI)** across numerical features and predicted CTR distributions, tracks missing-value spikes, and exposes `POST /feedback` + `GET /monitor` for delayed ground-truth click evaluation.

---

## Held-Out Test Benchmark (`22,500` Test Impressions)

Evaluated via `python -m src.train --n-trials 12`:

| Model | ROC-AUC | PR-AUC | Log Loss | RIG | Brier Score | ECE | Cal Ratio (Pred/Actual) |
|-------|---------|--------|----------|-----|-------------|-----|-------------------------|
| Logistic Regression (`Hashed`) | 0.7047 | 0.0801 | 0.1236 | 0.0579 | 0.0276 | 0.0018 | 1.056 |
| Logistic Regression (`Balanced`) | 0.7014 | 0.0750 | 0.5995 | -3.5707 | 0.2059 | 0.3832 | 14.225 |
| XGBoost (`Baseline`) | 0.7391 | 0.0972 | 0.1197 | 0.0874 | 0.0272 | 0.0015 | 1.050 |
| LightGBM (`Optuna-Tuned`) | 0.7398 | 0.1061 | 0.1195 | 0.0889 | 0.0271 | 0.0021 | 1.055 |
| **LightGBM (`Optuna + Platt Calibrated`)** | **0.7398** | **0.1061** | **0.1194** | **0.0894** | **0.0271** | **0.0007** | **1.012** |
| LightGBM (`Optuna + Isotonic Calibrated`) | 0.7373 | 0.0948 | 0.1200 | 0.0853 | 0.0272 | 0.0006 | 1.011 |

### Measured Inference Latency (`artifacts/best_model.pkl` on raw DataFrame input)
- **Single-impression (`p50` / `p95` / `p99`):** `8.51 ms` / `12.78 ms` / `15.12 ms`
- **Batch (`1,000` impressions):** `453.55 ms` (`2,204.8 req/s`)

---

## Quickstart

### 1. Install Dependencies
```bash
git clone https://github.com/sahelidgp/AdPulse-Real-Time-Ad-Click-Prediction-Optimization-System.git
cd AdPulse-Real-Time-Ad-Click-Prediction-Optimization-System

python -m venv venv
venv\Scripts\activate         # Windows
# source venv/bin/activate    # Linux/Mac

pip install -r requirements.txt
```

### 2. Train, Tune & Log to MLflow
```bash
python -m src.train --n-trials 12
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

### 3. Run FastAPI Prediction Service
```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000
```
Endpoints: `GET /health`, `POST /predict`, `POST /predict/batch`, `POST /feedback`, `GET /monitor`.

### 4. Run Streamlit Console
```bash
streamlit run dashboard/app.py
```

### 5. Run With Docker
```bash
docker compose up --build
```

### 6. Run Tests
```bash
pytest -v
```

---

## Project Structure

```text
AdPulse-Real-Time-Ad-Click-Prediction-Optimization-System/
├── api/
│   └── main.py                 # FastAPI low-latency CTR serving & monitoring endpoints
├── artifacts/
│   ├── best_model.pkl          # Serialized preprocessing + Platt-calibrated LightGBM pipeline
│   ├── metrics.json            # Observed benchmark, calibration bins & latency metrics
│   ├── reference_stats.json    # Training quantiles & baseline CTR distribution for PSI drift
│   └── test_sample.parquet     # 300 held-out Criteo test impressions for UI/API demos
├── dashboard/
│   └── app.py                  # Streamlit benchmark, eCPM optimizer & PSI drift dashboard
├── data/
│   └── criteo_sample.parquet   # 150,000 real Criteo click log records
├── src/
│   ├── config.py               # Shared Criteo schema and paths
│   ├── data.py                 # Dataset loader and chronological splitter
│   ├── features.py             # Numeric log-transforms, FeatureHasher, OOF Target/Freq encoders
│   ├── evaluate.py             # ROC-AUC, PR-AUC, Log Loss, RIG, Brier Score, ECE
│   ├── monitoring.py           # PSI feature/prediction drift & delayed-feedback utilities
│   └── train.py                # Optuna tuning, calibration, MLflow logging, latency benchmarks
├── tests/
│   └── test_adpulse.py         # Unit, parity, FastAPI, drift, and Streamlit tests
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
└── requirements.txt
```

import os
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from api.main import app, load_artifacts
from src.config import ALL_FEATURES, BEST_MODEL_PATH, NUMERIC_FEATURES, PROJECT_ROOT
from src.evaluate import compute_ece, evaluate_ctr_predictions
from src.features import CriteoHashTransformer, CriteoNumericTransformer, CriteoTreeFeaturePreprocessor
from src.monitoring import build_reference_stats, compute_psi, detect_drift


def _make_sample_df(n: int = 20) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    data = {}
    for col in NUMERIC_FEATURES:
        vals = rng.integers(0, 500, size=n).astype(float)
        vals[0] = np.nan
        vals[1] = -2.0
        data[col] = vals
    for i in range(1, 27):
        col = f"categorical_feature_{i}"
        tokens = [f"tok_{j % 5}" for j in range(n)]
        tokens[0] = None
        data[col] = tokens
    return pd.DataFrame(data, columns=ALL_FEATURES)


def test_numeric_and_hash_transformers():
    df = _make_sample_df(16)
    num_t = CriteoNumericTransformer(scale=True).fit(df)
    out_num = num_t.transform(df)
    assert out_num.shape[0] == 16
    assert not np.isnan(out_num).any()

    hash_t = CriteoHashTransformer(n_features=64).fit(df)
    out_hash = hash_t.transform(df)
    assert out_hash.shape == (16, 64)


def test_tree_preprocessor_single_vs_batch_parity():
    df = _make_sample_df(40)
    y = pd.Series(([0, 0, 0, 1] * 10)[:40])
    prep = CriteoTreeFeaturePreprocessor().fit(df, y)

    # Single-row fast path vs batch path on unseen token
    test_df = _make_sample_df(2)
    test_df.loc[0, "categorical_feature_1"] = "brand_new_unseen_ad_id"
    batch_out = prep.transform(pd.concat([test_df] * 20, ignore_index=True))[:1]
    single_out = prep.transform(test_df.iloc[[0]])
    assert np.allclose(single_out, batch_out, atol=1e-5)


def test_metrics_and_drift_detection():
    y_true = np.array([0, 0, 0, 0, 1, 0, 0, 1, 0, 0])
    y_prob = np.array([0.05, 0.08, 0.1, 0.12, 0.65, 0.09, 0.07, 0.72, 0.11, 0.06])
    metrics = evaluate_ctr_predictions(y_true, y_prob, threshold=0.3)
    assert 0.0 <= metrics["roc_auc"] <= 1.0
    assert 0.0 <= metrics["ece"] <= 1.0
    assert metrics["log_loss"] > 0.0
    assert compute_ece(y_true, y_prob) >= 0.0

    ref_df = _make_sample_df(100)
    ref_stats = build_reference_stats(ref_df, np.full(100, 0.03))
    assert compute_psi(np.arange(100), np.arange(100)) < 0.05

    shifted_df = ref_df.copy()
    shifted_df["integer_feature_1"] = 50_000.0
    report = detect_drift(shifted_df, np.full(100, 0.45), ref_stats)
    assert report["overall_status"] in ("WARN", "ALERT")


def test_fastapi_endpoints():
    load_artifacts()
    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    payload = {
        "integer_feature_1": 12.0,
        "integer_feature_2": 3.0,
        "integer_feature_8": 5.0,
        "categorical_feature_1": "unseen_hash_xyz",
        "categorical_feature_6": "fe6b92e5",
        "bid_cpm": 4.0,
    }
    pred = client.post("/predict", json=payload)
    assert pred.status_code == 200
    body = pred.json()
    assert 0.0 <= body["predicted_ctr"] <= 1.0
    assert abs(body["expected_ecpm"] - body["predicted_ctr"] * 4.0) < 1e-4

    batch = client.post("/predict/batch", json={"records": [payload] * 6})
    assert batch.status_code == 200
    assert batch.json()["count"] == 6

    fb = client.post(
        "/feedback",
        json={
            "observations": [
                {"predicted_ctr": 0.05, "actual_click": 0},
                {"predicted_ctr": 0.35, "actual_click": 1},
            ]
        },
    )
    assert fb.status_code == 200
    assert fb.json()["total_feedback_labels"] >= 2

    mon = client.get("/monitor")
    assert mon.status_code == 200
    assert mon.json()["total_predictions_served"] >= 7


def test_streamlit_dashboard():
    app_path = os.path.join(PROJECT_ROOT, "dashboard", "app.py")
    at = AppTest.from_file(app_path, default_timeout=30)
    at.run(timeout=30)
    assert not at.exception, f"Streamlit dashboard error: {at.exception}"

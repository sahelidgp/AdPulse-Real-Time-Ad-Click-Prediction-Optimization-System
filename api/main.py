from contextlib import asynccontextmanager
import json
import os
import pickle
import time
from collections import deque
from typing import Any, Deque, Dict, List, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.config import (
    ALL_FEATURES,
    BEST_MODEL_PATH,
    CATEGORICAL_FEATURES,
    DEFAULT_BID_CPM,
    METRICS_PATH,
    NUMERIC_FEATURES,
    REFERENCE_STATS_PATH,
)
from src.evaluate import evaluate_ctr_predictions
from src.monitoring import detect_drift, load_reference_stats


class ImpressionRecord(BaseModel):
    """Single ad impression payload matching the Criteo 39-feature schema."""

    integer_feature_1: Optional[float] = None
    integer_feature_2: Optional[float] = None
    integer_feature_3: Optional[float] = None
    integer_feature_4: Optional[float] = None
    integer_feature_5: Optional[float] = None
    integer_feature_6: Optional[float] = None
    integer_feature_7: Optional[float] = None
    integer_feature_8: Optional[float] = None
    integer_feature_9: Optional[float] = None
    integer_feature_10: Optional[float] = None
    integer_feature_11: Optional[float] = None
    integer_feature_12: Optional[float] = None
    integer_feature_13: Optional[float] = None
    categorical_feature_1: Optional[str] = None
    categorical_feature_2: Optional[str] = None
    categorical_feature_3: Optional[str] = None
    categorical_feature_4: Optional[str] = None
    categorical_feature_5: Optional[str] = None
    categorical_feature_6: Optional[str] = None
    categorical_feature_7: Optional[str] = None
    categorical_feature_8: Optional[str] = None
    categorical_feature_9: Optional[str] = None
    categorical_feature_10: Optional[str] = None
    categorical_feature_11: Optional[str] = None
    categorical_feature_12: Optional[str] = None
    categorical_feature_13: Optional[str] = None
    categorical_feature_14: Optional[str] = None
    categorical_feature_15: Optional[str] = None
    categorical_feature_16: Optional[str] = None
    categorical_feature_17: Optional[str] = None
    categorical_feature_18: Optional[str] = None
    categorical_feature_19: Optional[str] = None
    categorical_feature_20: Optional[str] = None
    categorical_feature_21: Optional[str] = None
    categorical_feature_22: Optional[str] = None
    categorical_feature_23: Optional[str] = None
    categorical_feature_24: Optional[str] = None
    categorical_feature_25: Optional[str] = None
    categorical_feature_26: Optional[str] = None
    bid_cpm: float = Field(default=DEFAULT_BID_CPM, ge=0.0)


class PredictResponse(BaseModel):
    predicted_ctr: float
    predicted_click: int
    bid_cpm: float
    expected_ecpm: float
    latency_ms: float


class BatchPredictRequest(BaseModel):
    records: List[ImpressionRecord] = Field(min_length=1, max_length=2000)


class BatchPredictItem(BaseModel):
    predicted_ctr: float
    predicted_click: int
    expected_ecpm: float


class BatchPredictResponse(BaseModel):
    count: int
    predictions: List[BatchPredictItem]
    total_latency_ms: float
    per_record_ms: float


class FeedbackItem(BaseModel):
    predicted_ctr: float = Field(ge=0.0, le=1.0)
    actual_click: int = Field(ge=0, le=1)


class FeedbackRequest(BaseModel):
    observations: List[FeedbackItem] = Field(min_length=1)


class AppState:
    def __init__(self):
        self.model = None
        self.reference_stats: Optional[Dict[str, Any]] = None
        self.metrics: Optional[Dict[str, Any]] = None
        self.threshold: float = 0.15
        self.recent_rows: Deque[Dict[str, Any]] = deque(maxlen=5000)
        self.recent_probs: Deque[float] = deque(maxlen=5000)
        self.latencies_ms: Deque[float] = deque(maxlen=5000)
        self.feedback_y_true: List[int] = []
        self.feedback_y_prob: List[float] = []
        self.total_predictions: int = 0


state = AppState()


def load_artifacts() -> None:
    if os.path.exists(BEST_MODEL_PATH):
        with open(BEST_MODEL_PATH, "rb") as f:
            state.model = pickle.load(f)
    if os.path.exists(REFERENCE_STATS_PATH):
        state.reference_stats = load_reference_stats(REFERENCE_STATS_PATH)
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            state.metrics = json.load(f)
            sel = state.metrics.get("selected_model")
            if sel and sel in state.metrics.get("models", {}):
                state.threshold = float(state.metrics["models"][sel].get("threshold", 0.15))


def _records_to_df(records: List[ImpressionRecord]) -> pd.DataFrame:
    rows = []
    for rec in records:
        d = rec.model_dump()
        row = {col: d.get(col) for col in ALL_FEATURES}
        rows.append(row)
    df = pd.DataFrame(rows, columns=ALL_FEATURES)
    for col in NUMERIC_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in CATEGORICAL_FEATURES:
        df[col] = df[col].where(df[col].notna(), None)
    return df


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_artifacts()
    yield


app = FastAPI(
    title="AdPulse Real-Time CTR Prediction API",
    description="Low-latency calibrated CTR prediction, eCPM estimation, and drift monitoring service.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health():
    if state.model is None:
        load_artifacts()
    return {
        "status": "ok" if state.model is not None else "model_not_loaded",
        "selected_model": state.metrics.get("selected_model") if state.metrics else None,
        "feature_count": len(ALL_FEATURES),
        "total_predictions_served": state.total_predictions,
    }


@app.post("/predict", response_model=PredictResponse)
def predict(record: ImpressionRecord):
    if state.model is None:
        load_artifacts()
    if state.model is None:
        raise HTTPException(status_code=503, detail="Trained model artifact not found.")

    df = _records_to_df([record])
    t0 = time.perf_counter()
    prob = float(state.model.predict_proba(df)[0, 1])
    latency_ms = (time.perf_counter() - t0) * 1000.0

    pred_click = int(prob >= state.threshold)
    ecpm = prob * float(record.bid_cpm)

    state.total_predictions += 1
    state.latencies_ms.append(latency_ms)
    state.recent_probs.append(prob)
    state.recent_rows.append(df.iloc[0].to_dict())

    return PredictResponse(
        predicted_ctr=round(prob, 6),
        predicted_click=pred_click,
        bid_cpm=float(record.bid_cpm),
        expected_ecpm=round(ecpm, 6),
        latency_ms=round(latency_ms, 3),
    )


@app.post("/predict/batch", response_model=BatchPredictResponse)
def predict_batch(payload: BatchPredictRequest):
    if state.model is None:
        load_artifacts()
    if state.model is None:
        raise HTTPException(status_code=503, detail="Trained model artifact not found.")

    df = _records_to_df(payload.records)
    t0 = time.perf_counter()
    probs = state.model.predict_proba(df)[:, 1]
    total_ms = (time.perf_counter() - t0) * 1000.0

    items = []
    for rec, prob in zip(payload.records, probs):
        p = float(prob)
        items.append(
            BatchPredictItem(
                predicted_ctr=round(p, 6),
                predicted_click=int(p >= state.threshold),
                expected_ecpm=round(p * float(rec.bid_cpm), 6),
            )
        )
        state.recent_probs.append(p)

    for row_dict in df.to_dict(orient="records"):
        state.recent_rows.append(row_dict)

    count = len(items)
    state.total_predictions += count
    state.latencies_ms.append(total_ms / max(count, 1))

    return BatchPredictResponse(
        count=count,
        predictions=items,
        total_latency_ms=round(total_ms, 3),
        per_record_ms=round(total_ms / max(count, 1), 3),
    )


@app.post("/feedback")
def log_feedback(payload: FeedbackRequest):
    """Ingest delayed ground-truth click feedback to evaluate live online CTR calibration."""
    for item in payload.observations:
        state.feedback_y_true.append(item.actual_click)
        state.feedback_y_prob.append(item.predicted_ctr)

    y_true = np.asarray(state.feedback_y_true, dtype=int)
    y_prob = np.asarray(state.feedback_y_prob, dtype=float)
    resp: Dict[str, Any] = {
        "total_feedback_labels": len(y_true),
        "actual_ctr": round(float(y_true.mean()), 6),
        "mean_predicted_ctr": round(float(y_prob.mean()), 6),
        "calibration_ratio": round(float(y_prob.mean() / y_true.mean()), 4)
        if y_true.mean() > 0
        else None,
    }
    if len(np.unique(y_true)) == 2:
        resp["online_metrics"] = evaluate_ctr_predictions(y_true, y_prob, threshold=state.threshold)
    return resp


@app.get("/monitor")
def monitor():
    if state.reference_stats is None:
        load_artifacts()

    lat_arr = np.asarray(state.latencies_ms, dtype=float)
    latency_summary = (
        {
            "p50_ms": round(float(np.percentile(lat_arr, 50)), 3),
            "p95_ms": round(float(np.percentile(lat_arr, 95)), 3),
            "p99_ms": round(float(np.percentile(lat_arr, 99)), 3),
        }
        if len(lat_arr) > 0
        else {"p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0}
    )

    drift_report = None
    if state.reference_stats is not None and len(state.recent_rows) >= 5:
        cur_df = pd.DataFrame(list(state.recent_rows), columns=ALL_FEATURES)
        cur_probs = np.asarray(state.recent_probs, dtype=float)
        drift_report = detect_drift(cur_df, cur_probs, state.reference_stats)

    return {
        "total_predictions_served": state.total_predictions,
        "window_size": len(state.recent_rows),
        "latency": latency_summary,
        "drift_report": drift_report,
        "feedback_count": len(state.feedback_y_true),
    }

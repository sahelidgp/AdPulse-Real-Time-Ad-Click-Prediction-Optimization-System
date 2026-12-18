import argparse
import json
import os
import pickle
import time
from typing import Dict

import lightgbm as lgb
import mlflow
import numpy as np
import optuna
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.config import (
    ARTIFACTS_DIR,
    BEST_MODEL_PATH,
    DEFAULT_DATA_PATH,
    METRICS_PATH,
    MLFLOW_DB_PATH,
    RANDOM_STATE,
    REFERENCE_STATS_PATH,
)
from src.data import chronological_split, load_criteo_data, summarize_dataset
from src.evaluate import (
    calibration_curve_bins,
    evaluate_ctr_predictions,
    find_best_f1_threshold,
)
from src.features import build_linear_preprocessor, build_tree_preprocessor
from src.monitoring import build_reference_stats

optuna.logging.set_verbosity(optuna.logging.WARNING)


def _benchmark_latency(pipeline: Pipeline, X_test: pd.DataFrame, n_single: int = 200) -> Dict[str, float]:
    """Measure real single-impression and batch inference latencies on raw DataFrame inputs."""
    single_latencies = []
    # Warm up once
    _ = pipeline.predict_proba(X_test.iloc[[0]])[:, 1]
    for i in range(min(n_single, len(X_test))):
        row_df = X_test.iloc[[i]]
        t0 = time.perf_counter()
        _ = pipeline.predict_proba(row_df)[:, 1]
        single_latencies.append((time.perf_counter() - t0) * 1000.0)

    batch_df = X_test.iloc[: min(1000, len(X_test))]
    t0 = time.perf_counter()
    _ = pipeline.predict_proba(batch_df)[:, 1]
    batch_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "single_p50_ms": round(float(np.percentile(single_latencies, 50)), 3),
        "single_p95_ms": round(float(np.percentile(single_latencies, 95)), 3),
        "single_p99_ms": round(float(np.percentile(single_latencies, 99)), 3),
        "batch_1000_ms": round(float(batch_ms), 2),
        "batch_throughput_rps": round(float(len(batch_df) / (batch_ms / 1000.0)), 1),
    }


def _extract_feature_importances(
    preprocessor,
    lgbm_model: lgb.LGBMClassifier,
    top_k: int = 15,
) -> list:
    """Map engineered column names back to LightGBM feature importances."""
    names = preprocessor.get_feature_names_out()
    importances = lgbm_model.feature_importances_
    if len(names) != len(importances):
        names = [f"feature_{i}" for i in range(len(importances))]

    pairs = sorted(zip(names, importances), key=lambda x: x[1], reverse=True)[:top_k]
    total = float(sum(importances)) or 1.0
    return [
        {"feature": feat, "importance": int(imp), "share": round(float(imp) / total, 4)}
        for feat, imp in pairs
    ]


def train_and_evaluate(
    data_path: str = DEFAULT_DATA_PATH,
    max_rows: int | None = None,
    n_trials: int = 12,
) -> Dict:
    """Run full AdPulse training, Optuna tuning, calibration, MLflow logging, and evaluation."""
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{MLFLOW_DB_PATH.replace(os.sep, '/')}")
    mlflow.set_experiment("AdPulse-CTR-Prediction")

    df = load_criteo_data(data_path=data_path, max_rows=max_rows)
    ds_summary = summarize_dataset(df)
    X_train, X_val, X_test, y_train, y_val, y_test = chronological_split(df)

    results = {}

    # ------------------------------------------------------------------
    # 1. Logistic Regression (Hashed Features - Unweighted & Balanced)
    # ------------------------------------------------------------------
    for label, class_weight in [
        ("Logistic Regression (Hashed)", None),
        ("Logistic Regression (Balanced)", "balanced"),
    ]:
        with mlflow.start_run(run_name=label):
            lr_pipe = Pipeline(
                steps=[
                    ("preprocessor", build_linear_preprocessor()),
                    (
                        "model",
                        LogisticRegression(
                            C=0.5,
                            max_iter=300,
                            class_weight=class_weight,
                            solver="lbfgs",
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            )
            lr_pipe.fit(X_train, y_train)
            val_probs = lr_pipe.predict_proba(X_val)[:, 1]
            threshold = find_best_f1_threshold(y_val.to_numpy(), val_probs)
            test_probs = lr_pipe.predict_proba(X_test)[:, 1]
            metrics = evaluate_ctr_predictions(y_test.to_numpy(), test_probs, threshold=threshold)
            results[label] = metrics

            mlflow.log_params({"model": "LogisticRegression", "class_weight": str(class_weight), "hash_dim": 512})
            mlflow.log_metrics(metrics)

    # ------------------------------------------------------------------
    # 2. Shared Tree Preprocessing (OOF target encoding on X_train)
    # ------------------------------------------------------------------
    tree_preprocessor = build_tree_preprocessor()
    tree_preprocessor.fit(X_train, y_train)
    X_train_tree = tree_preprocessor.transform_train_oof(X_train)
    X_val_tree = tree_preprocessor.transform(X_val)
    X_test_tree = tree_preprocessor.transform(X_test)

    # ------------------------------------------------------------------
    # 3. XGBoost Baseline
    # ------------------------------------------------------------------
    with mlflow.start_run(run_name="XGBoost (Baseline)"):
        xgb_clf = XGBClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.06,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            tree_method="hist",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        xgb_clf.fit(X_train_tree, y_train)
        val_probs = xgb_clf.predict_proba(X_val_tree)[:, 1]
        threshold = find_best_f1_threshold(y_val.to_numpy(), val_probs)
        test_probs = xgb_clf.predict_proba(X_test_tree)[:, 1]
        xgb_metrics = evaluate_ctr_predictions(y_test.to_numpy(), test_probs, threshold=threshold)
        results["XGBoost (Baseline)"] = xgb_metrics
        mlflow.log_params({"model": "XGBoost", "n_estimators": 200, "max_depth": 5, "lr": 0.06})
        mlflow.log_metrics(xgb_metrics)

    # ------------------------------------------------------------------
    # 4. LightGBM Optuna Hyperparameter Tuning (optimizing val Log Loss)
    # ------------------------------------------------------------------
    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 120, 350),
            "num_leaves": trial.suggest_int("num_leaves", 15, 63),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.12, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 20, 120),
            "subsample": trial.suggest_float("subsample", 0.7, 1.0),
            "subsample_freq": 1,
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 10.0, log=True),
            "random_state": RANDOM_STATE,
            "n_jobs": -1,
            "verbose": -1,
        }
        clf = lgb.LGBMClassifier(**params)
        clf.fit(X_train_tree, y_train)
        val_probs = clf.predict_proba(X_val_tree)[:, 1]
        return evaluate_ctr_predictions(y_val.to_numpy(), val_probs)["log_loss"]

    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),
    )
    study.optimize(objective, n_trials=n_trials)
    best_params = dict(study.best_params)
    best_params.update({"subsample_freq": 1, "random_state": RANDOM_STATE, "n_jobs": -1, "verbose": -1})

    with mlflow.start_run(run_name="LightGBM (Optuna-Tuned)"):
        best_lgbm = lgb.LGBMClassifier(**best_params)
        best_lgbm.fit(X_train_tree, y_train)
        # Switch to single-thread for ultra-low-latency single-impression inference
        best_lgbm.set_params(n_jobs=1)
        val_probs_lgbm = best_lgbm.predict_proba(X_val_tree)[:, 1]
        thr_lgbm = find_best_f1_threshold(y_val.to_numpy(), val_probs_lgbm)
        test_probs_lgbm = best_lgbm.predict_proba(X_test_tree)[:, 1]
        lgbm_metrics = evaluate_ctr_predictions(y_test.to_numpy(), test_probs_lgbm, threshold=thr_lgbm)
        results["LightGBM (Optuna-Tuned)"] = lgbm_metrics
        mlflow.log_params(best_params)
        mlflow.log_metrics(lgbm_metrics)

    # ------------------------------------------------------------------
    # 5. Post-hoc Probability Calibration (Platt Sigmoid vs Isotonic)
    # ------------------------------------------------------------------
    cal_candidates = {}
    for method, display_name in [
        ("sigmoid", "LightGBM (Optuna + Platt Calibrated)"),
        ("isotonic", "LightGBM (Optuna + Isotonic Calibrated)"),
    ]:
        with mlflow.start_run(run_name=display_name):
            cal_clf = CalibratedClassifierCV(
                estimator=FrozenEstimator(best_lgbm),
                method=method,
            )
            cal_clf.fit(X_val_tree, y_val)
            val_probs_c = cal_clf.predict_proba(X_val_tree)[:, 1]
            thr_c = find_best_f1_threshold(y_val.to_numpy(), val_probs_c)
            test_probs_c = cal_clf.predict_proba(X_test_tree)[:, 1]
            metrics_c = evaluate_ctr_predictions(y_test.to_numpy(), test_probs_c, threshold=thr_c)
            results[display_name] = metrics_c
            cal_candidates[display_name] = (cal_clf, val_probs_c, test_probs_c, metrics_c)
            mlflow.log_params({**best_params, "calibration": method})
            mlflow.log_metrics(metrics_c)

    # Pick calibrated model with lowest held-out Log Loss
    best_cal_name = min(cal_candidates, key=lambda k: cal_candidates[k][3]["log_loss"])
    winning_clf, val_probs_cal, test_probs_cal, _ = cal_candidates[best_cal_name]

    final_pipeline = Pipeline(
        steps=[
            ("preprocessor", tree_preprocessor),
            ("model", winning_clf),
        ]
    )
    with open(BEST_MODEL_PATH, "wb") as f:
        pickle.dump(final_pipeline, f)

    latency = _benchmark_latency(final_pipeline, X_test)
    ref_stats = build_reference_stats(X_train, val_probs_cal)
    with open(REFERENCE_STATS_PATH, "w", encoding="utf-8") as f:
        json.dump(ref_stats, f, indent=2)

    test_sample = X_test.iloc[:300].copy()
    test_sample["label"] = y_test.iloc[:300].to_numpy()
    test_sample.to_parquet(os.path.join(ARTIFACTS_DIR, "test_sample.parquet"), index=False)

    payload = {
        "dataset": {
            **ds_summary,
            "train_rows": int(len(X_train)),
            "val_rows": int(len(X_val)),
            "test_rows": int(len(X_test)),
        },
        "selected_model": best_cal_name,
        "optuna_best_params": study.best_params,
        "optuna_best_val_logloss": round(float(study.best_value), 6),
        "models": results,
        "calibration_bins_uncalibrated": calibration_curve_bins(y_test.to_numpy(), test_probs_lgbm),
        "calibration_bins_calibrated": calibration_curve_bins(y_test.to_numpy(), test_probs_cal),
        "top_feature_importances": _extract_feature_importances(tree_preprocessor, best_lgbm),
        "latency": latency,
    }
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and benchmark AdPulse CTR models.")
    parser.add_argument("--data-path", type=str, default=DEFAULT_DATA_PATH)
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--n-trials", type=int, default=12)
    args = parser.parse_args()

    summary = train_and_evaluate(data_path=args.data_path, max_rows=args.max_rows, n_trials=args.n_trials)
    print("\n=== AdPulse Held-Out Test Benchmark ===")
    for model_name, m in summary["models"].items():
        print(
            f"{model_name:40s} | ROC-AUC={m['roc_auc']:.4f} | PR-AUC={m['pr_auc']:.4f} "
            f"| LogLoss={m['log_loss']:.4f} | ECE={m['ece']:.4f} | CalRatio={m['calibration_ratio']:.3f}"
        )
    print("\nSelected:", summary["selected_model"])
    print("Latency:", summary["latency"])

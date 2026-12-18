import json
import os
import pickle
import time

import numpy as np
import pandas as pd
import streamlit as st

from src.config import (
    ALL_FEATURES,
    ARTIFACTS_DIR,
    BEST_MODEL_PATH,
    CATEGORICAL_FEATURES,
    DEFAULT_BID_CPM,
    METRICS_PATH,
    NUMERIC_FEATURES,
    REFERENCE_STATS_PATH,
)
from src.monitoring import detect_drift, load_reference_stats

st.set_page_config(
    page_title="AdPulse | Real-Time Ad CTR Prediction & Optimization",
    page_icon="📡",
    layout="wide",
)


@st.cache_resource
def load_assets():
    with open(BEST_MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        metrics = json.load(f)
    ref_stats = load_reference_stats(REFERENCE_STATS_PATH)
    test_sample_path = os.path.join(ARTIFACTS_DIR, "test_sample.parquet")
    test_df = pd.read_parquet(test_sample_path) if os.path.exists(test_sample_path) else pd.DataFrame()
    return model, metrics, ref_stats, test_df


if not os.path.exists(BEST_MODEL_PATH) or not os.path.exists(METRICS_PATH):
    st.error("Trained artifacts not found. Run `python -m src.train` first.")
    st.stop()

model, metrics_data, ref_stats, test_df = load_assets()
ds = metrics_data["dataset"]
selected_name = metrics_data["selected_model"]
selected_metrics = metrics_data["models"][selected_name]
latency = metrics_data["latency"]

st.title("📡 AdPulse — Real-Time Ad CTR Prediction & Optimization")
st.caption(
    f"Trained on {ds['rows']:,} real Criteo Click Logs (Base CTR: {ds['ctr']:.2%}) | "
    f"Selected Model: **{selected_name}**"
)

with st.sidebar:
    st.header("Production Summary")
    st.metric("Held-Out ROC-AUC", f"{selected_metrics['roc_auc']:.4f}")
    st.metric("Held-Out PR-AUC", f"{selected_metrics['pr_auc']:.4f}")
    st.metric("Held-Out Log Loss", f"{selected_metrics['log_loss']:.4f}")
    st.metric("Calibration ECE", f"{selected_metrics['ece']:.4f}")
    st.metric("Single-Request p50", f"{latency['single_p50_ms']:.2f} ms")
    st.metric("Batch Throughput", f"{latency['batch_throughput_rps']:,.0f} req/s")

tab1, tab2, tab3 = st.tabs(
    ["📊 Model Benchmark & Calibration", "🎯 Live CTR & eCPM Optimizer", "🛡️ Drift & Latency Monitor"]
)

# ------------------------------------------------------------------
# TAB 1: Model Benchmark & Calibration
# ------------------------------------------------------------------
with tab1:
    st.subheader("Chronological Held-Out Test Comparison")
    rows = []
    for name, m in metrics_data["models"].items():
        rows.append(
            {
                "Model": name,
                "ROC-AUC": round(m["roc_auc"], 4),
                "PR-AUC": round(m["pr_auc"], 4),
                "Log Loss": round(m["log_loss"], 4),
                "RIG": round(m["rig"], 4),
                "Brier Score": round(m["brier_score"], 4),
                "ECE": round(m["ece"], 4),
                "Cal Ratio (Pred/Actual)": round(m["calibration_ratio"], 3),
                "Recall": round(m["recall"], 4),
            }
        )
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("Probability Calibration (Reliability Curve)")
        uncal = pd.DataFrame(metrics_data["calibration_bins_uncalibrated"]).assign(
            Model="Uncalibrated LightGBM"
        )
        cal = pd.DataFrame(metrics_data["calibration_bins_calibrated"]).assign(
            Model="Platt-Calibrated LightGBM"
        )
        cal_plot = pd.concat([uncal, cal], ignore_index=True)
        st.line_chart(
            cal_plot,
            x="mean_predicted_ctr",
            y="observed_ctr",
            color="Model",
        )
        st.caption(
            "Closer alignment to y = x indicates predicted CTR matches true observed click frequency."
        )

    with col_right:
        st.subheader("Top Engineered Feature Importances")
        fi_df = pd.DataFrame(metrics_data["top_feature_importances"])
        st.bar_chart(fi_df.set_index("feature")["share"])

# ------------------------------------------------------------------
# TAB 2: Live CTR & eCPM Optimizer
# ------------------------------------------------------------------
with tab2:
    st.subheader("Single-Impression Prediction & Auction eCPM Ranking")
    if test_df.empty:
        st.warning("No held-out sample found in artifacts/test_sample.parquet.")
    else:
        sample_idx = st.number_input(
            "Select held-out Criteo test impression index",
            min_value=0,
            max_value=len(test_df) - 1,
            value=0,
            step=1,
        )
        base_row = test_df.iloc[int(sample_idx)][ALL_FEATURES].copy()
        actual_label = int(test_df.iloc[int(sample_idx)]["label"])

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            int1 = st.number_input(
                "integer_feature_1",
                value=float(base_row["integer_feature_1"])
                if pd.notna(base_row["integer_feature_1"])
                else 0.0,
            )
        with c2:
            int3 = st.number_input(
                "integer_feature_3",
                value=float(base_row["integer_feature_3"])
                if pd.notna(base_row["integer_feature_3"])
                else 0.0,
            )
        with c3:
            int8 = st.number_input(
                "integer_feature_8",
                value=float(base_row["integer_feature_8"])
                if pd.notna(base_row["integer_feature_8"])
                else 0.0,
            )
        with c4:
            bid_cpm = st.number_input(
                "Publisher Bid CPM ($)", min_value=0.1, max_value=50.0, value=DEFAULT_BID_CPM, step=0.25
            )

        edited = base_row.to_dict()
        edited["integer_feature_1"] = int1
        edited["integer_feature_3"] = int3
        edited["integer_feature_8"] = int8
        input_df = pd.DataFrame([edited], columns=ALL_FEATURES)

        t0 = time.perf_counter()
        pred_ctr = float(model.predict_proba(input_df)[0, 1])
        infer_ms = (time.perf_counter() - t0) * 1000.0
        ecpm = pred_ctr * bid_cpm

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Predicted CTR", f"{pred_ctr:.3%}")
        m2.metric("Expected eCPM", f"${ecpm:.4f}")
        m3.metric("Inference Latency", f"{infer_ms:.2f} ms")
        m4.metric("Ground-Truth Label", "Clicked (1)" if actual_label == 1 else "No Click (0)")

        st.markdown("---")
        st.subheader("Multi-Ad Auction Ranking Simulation")
        st.caption("Ranks 3 candidate ads for this impression context by Expected eCPM = Predicted CTR × Bid CPM.")
        candidate_indices = [
            int(sample_idx),
            (int(sample_idx) + 17) % len(test_df),
            (int(sample_idx) + 43) % len(test_df),
        ]
        bids = [bid_cpm, round(bid_cpm * 0.85, 2), round(bid_cpm * 1.15, 2)]
        auction_rows = []
        for slot, (idx, b) in enumerate(zip(candidate_indices, bids), start=1):
            cand_df = test_df.iloc[[idx]][ALL_FEATURES]
            p = float(model.predict_proba(cand_df)[0, 1])
            auction_rows.append(
                {
                    "Candidate Ad": f"Ad_{slot} (Test #{idx})",
                    "Bid CPM ($)": b,
                    "Predicted CTR": round(p, 5),
                    "Expected eCPM ($)": round(p * b, 5),
                }
            )
        auction_df = pd.DataFrame(auction_rows).sort_values("Expected eCPM ($)", ascending=False)
        st.dataframe(auction_df, use_container_width=True, hide_index=True)

# ------------------------------------------------------------------
# TAB 3: Drift & Latency Monitor
# ------------------------------------------------------------------
with tab3:
    st.subheader("Feature & Prediction Drift Detection (PSI)")
    if test_df.empty:
        st.warning("No test slice available for drift simulation.")
    else:
        shift_factor = st.slider(
            "Simulate Production Feature Shift (multiplier on numeric counts + extra missingness)",
            min_value=1.0,
            max_value=5.0,
            value=1.0,
            step=0.5,
        )
        extra_nulls = st.slider("Simulate Missing Telemetry Rate", 0.0, 0.4, 0.0, 0.05)

        sim_df = test_df[ALL_FEATURES].copy()
        if shift_factor > 1.0:
            for col in ["integer_feature_1", "integer_feature_3", "integer_feature_8"]:
                sim_df[col] = sim_df[col] * shift_factor
        if extra_nulls > 0.0:
            rng = np.random.default_rng(42)
            for col in NUMERIC_FEATURES[:4]:
                mask = rng.random(len(sim_df)) < extra_nulls
                sim_df.loc[mask, col] = np.nan

        sim_probs = model.predict_proba(sim_df)[:, 1]
        report = detect_drift(sim_df, sim_probs, ref_stats)

        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Overall Drift Status", report["overall_status"])
        s2.metric("Max Feature PSI", f"{report['max_feature_psi']:.4f}")
        s3.metric("Prediction CTR PSI", f"{report['prediction_psi']:.4f}")
        s4.metric(
            "Mean Predicted CTR",
            f"{report['mean_predicted_ctr']:.3%}",
            delta=f"{(report['mean_predicted_ctr'] - report['reference_mean_ctr']):+.3%}",
        )

        feat_df = pd.DataFrame.from_dict(report["features"], orient="index").reset_index()
        feat_df = feat_df.rename(columns={"index": "Feature"})
        st.dataframe(feat_df, use_container_width=True, hide_index=True)

# =========================================================
# MULTIMODAL GEOPOLITICAL VOLATILITY DASHBOARD
# dashboard.py
# =========================================================

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap

from transformers import pipeline

import plotly.graph_objects as go
import plotly.express as px

# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="Geopolitical Oil Market Risk Intelligence",
    layout="wide"
)

# =========================================================
# TITLE
# =========================================================

st.title("Geopolitical Oil Market Risk Intelligence")

st.markdown("""
Dual-model pipeline:
- NLP narrative risk analysis
- Market stress prediction
- Future volatility forecasting
- Explainable AI using SHAP
""")

st.divider()

# =========================================================
# LOAD ASSETS
# =========================================================


@st.cache_resource
def load_assets():

    market_model = joblib.load("market_gri_model.pkl")
    vol_model = joblib.load("xgboost_volatility_model.pkl")

    explainer = shap.TreeExplainer(vol_model)

    latest_row = pd.read_csv("latest_row.csv")
    market_history = pd.read_csv("market_gri_full.csv")
    nlp_df = pd.read_csv("nlp_gri_results.csv")

    nlp_baseline = nlp_df["nlp_gri"].mean()

    classifier = pipeline(
        "zero-shot-classification",
        model="valhalla/distilbart-mnli-12-3"
    )

    finbert = pipeline(
        "text-classification",
        model="ProsusAI/finbert"
    )

    return (
        market_model,
        vol_model,
        explainer,
        latest_row,
        market_history,
        nlp_df,
        nlp_baseline,
        classifier,
        finbert
    )

# =========================================================
# LOAD
# =========================================================


(
    market_model,
    vol_model,
    explainer,
    latest_row,
    market_history,
    nlp_df,
    nlp_baseline,
    classifier,
    finbert
) = load_assets()

# =========================================================
# 🔥 SINGLE SOURCE OF TRUTH FUNCTION
# =========================================================


def get_volatility(final_input):
    return float(vol_model.predict(final_input)[0])

# =========================================================
# SESSION STATE
# =========================================================


defaults = {
    "nlp_gri": float(nlp_baseline),
    "event_type": "None",
    "sentiment_label": "Neutral",
    "sentiment_score": 0.0,
    "event_weight": 1.0,
    "market_gri": 0.0,
    "volatility": None,
    "regime": None,
    "shap_df": None
}

for key, val in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = val

# =========================================================
# NLP CONFIG
# =========================================================

candidate_labels = [
    "war", "oil supply disruption", "sanctions",
    "trade conflict", "terror attack",
    "geopolitical tension", "opec decision", "market crash"
]

event_weight_map = {
    "war": 1.0,
    "oil supply disruption": 0.95,
    "sanctions": 0.85,
    "terror attack": 0.80,
    "trade conflict": 0.70,
    "geopolitical tension": 0.65,
    "opec decision": 0.60,
    "market crash": 0.90
}

# =========================================================
# NLP FUNCTIONS
# =========================================================


def classify_event(headline):
    result = classifier(headline, candidate_labels)
    return result["labels"][0], result["scores"][0]


def analyse_sentiment(headline):
    result = finbert(headline)[0]
    return result["label"], result["score"]

# =========================================================
# LAYOUT
# =========================================================


left_col, right_col = st.columns(2)

# =========================================================
# LEFT — NLP
# =========================================================

with left_col:

    st.subheader("Mode A — Headline Risk Analysis")

    headline = st.text_area("Enter geopolitical headline")
    analyse_btn = st.button("Analyse Headline")

    if analyse_btn and headline.strip():

        event_type, confidence = classify_event(headline)
        sentiment_label, sentiment_score = analyse_sentiment(headline)

        signed_sentiment = (
            sentiment_score if sentiment_label.lower() == "positive"
            else -sentiment_score if sentiment_label.lower() == "negative"
            else 0
        )

        event_weight = event_weight_map.get(event_type, 0.5)

        nlp_gri = (
            0.6 * abs(signed_sentiment)
            + 0.4 * event_weight * confidence
        ) * 100

        st.session_state["nlp_gri"] = nlp_gri
        st.session_state["event_type"] = event_type
        st.session_state["sentiment_label"] = sentiment_label
        st.session_state["sentiment_score"] = signed_sentiment
        st.session_state["event_weight"] = event_weight

    st.markdown("### NLP Results")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.metric("Event Type", st.session_state["event_type"])

    with c2:
        st.metric("Sentiment", st.session_state["sentiment_label"])

    with c3:
        st.metric("NLP_GRI", f"{st.session_state['nlp_gri']:.2f}")

# =========================================================
# RIGHT — MARKET INPUTS
# =========================================================

with right_col:

    st.subheader("Mode B — Market Stress Inputs")

    important_features = [
        "vol_7", "vol_14", "vol_30",
        "CL=F_Close_ret", "GC=F_Close_ret", "NG=F_Close_ret",
        "^GSPC_Close_ret",
        "OPEC_x_vol", "War_x_vol", "Sanctions_x_oil"
    ]

    slider_values = {}

    for feature in important_features:

        if feature not in latest_row.columns:
            latest_row[feature] = 0

        default_val = float(latest_row[feature].iloc[0])
        range_size = max(abs(default_val) * 2, 1.0)

        slider_values[feature] = st.slider(
            feature,
            min_value=float(default_val - range_size),
            max_value=float(default_val + range_size),
            value=float(default_val),
            step=0.01
        )

    market_input = latest_row.copy()

    for feature, val in slider_values.items():
        market_input.loc[0, feature] = val

    market_features = list(market_model.feature_names_in_)

    for col in market_features:
        if col not in market_input.columns:
            market_input[col] = 0

    market_input = market_input[market_features]
    market_input = market_input.apply(pd.to_numeric, errors="coerce").fillna(0)

    try:
        market_prob = market_model.predict_proba(market_input)[0][1]
        market_gri = market_prob * 100

        st.session_state["market_gri"] = market_gri

        st.metric("Market_GRI", f"{market_gri:.2f}/100")

    except Exception as e:
        st.error(e)

# =========================================================
# FORECAST
# =========================================================

st.divider()

forecast_btn = st.button("Forecast Future Volatility",
                         use_container_width=True)

if forecast_btn:

    # =====================================================
    # 🔥 BUILD PURE MODEL INPUT (NO latest_row DEPENDENCY)
    # =====================================================

    features = list(vol_model.feature_names_in_)
    final_input = pd.DataFrame(np.zeros((1, len(features))), columns=features)

    # =====================================================
    # APPLY SLIDERS
    # =====================================================

    for feature, val in slider_values.items():
        if feature in final_input.columns:
            final_input.at[0, feature] = val

    # =====================================================
    # ADD NLP FEATURES
    # =====================================================

    final_input["nlp_gri"] = st.session_state["nlp_gri"]
    final_input["Market_GRI"] = st.session_state["market_gri"]
    final_input["sentiment_score"] = st.session_state["sentiment_score"]
    final_input["event_weight"] = st.session_state["event_weight"]

    # =====================================================
    # INTERACTIONS
    # =====================================================

    if "nlp_market_interaction" in final_input.columns:
        final_input["nlp_market_interaction"] = (
            final_input["nlp_gri"] * final_input["Market_GRI"]
        )

    if "oil_nlp_interaction" in final_input.columns and "oil_volatility_7" in final_input.columns:
        final_input["oil_nlp_interaction"] = (
            final_input["oil_volatility_7"] * final_input["nlp_gri"]
        )

    # =====================================================
    # ALIGN FEATURES
    # =====================================================

    final_input = final_input[features]
    final_input = final_input.apply(pd.to_numeric, errors="coerce").fillna(0)

    # =====================================================
    # 🔥 PREDICT (ONLY ONCE)
    # =====================================================

    predicted_volatility = float(vol_model.predict(final_input)[0])

    st.session_state["volatility"] = predicted_volatility

    # =====================================================
    # REGIME
    # =====================================================

    if predicted_volatility >= 70:
        regime = "High Stress"
    elif predicted_volatility >= 40:
        regime = "Moderate Risk"
    else:
        regime = "Low Risk"

    st.session_state["regime"] = regime

    # =====================================================
    # SHAP (SAME INPUT)
    # =====================================================

    shap_values = explainer(final_input)

    shap_df = pd.DataFrame({
        "feature": final_input.columns,
        "shap_value": shap_values.values[0]
    })

    shap_df["abs_val"] = shap_df["shap_value"].abs()

    st.session_state["shap_df"] = shap_df.sort_values(
        "abs_val", ascending=False
    ).head(8)
# =========================================================
# OUTPUTS
# =========================================================

if st.session_state["volatility"] is not None:

    st.divider()

    vol = st.session_state["volatility"]

    c1, c2, c3 = st.columns(3)

    with c1:
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=vol,
            title={"text": "Predicted Volatility"},
            gauge={
                "axis": {"range": [0, 100]},
                "steps": [
                    {"range": [0, 30], "color": "green"},
                    {"range": [30, 70], "color": "orange"},
                    {"range": [70, 100], "color": "red"}
                ]
            }
        ))
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        st.metric("NLP_GRI", f"{st.session_state['nlp_gri']:.2f}")
        st.metric("Market_GRI", f"{st.session_state['market_gri']:.2f}")
        st.metric("Volatility", f"{vol:.4f}")
        st.metric("Regime", st.session_state["regime"])

    with c3:
        if st.session_state["shap_df"] is not None:
            shap_fig = px.bar(
                st.session_state["shap_df"],
                x="shap_value",
                y="feature",
                orientation="h"
            )
            st.plotly_chart(shap_fig, use_container_width=True)

# =========================================================
# HISTORY
# =========================================================

st.divider()

st.subheader("Historical Market_GRI Trend")

market_history["Date"] = pd.to_datetime(market_history["Date"])

fig = px.line(market_history, x="Date", y="Market_GRI")

if st.session_state["market_gri"]:
    fig.add_scatter(
        x=[market_history["Date"].iloc[-1]],
        y=[st.session_state["market_gri"]],
        mode="markers",
        marker=dict(size=12, color="black")
    )

st.plotly_chart(fig, use_container_width=True)

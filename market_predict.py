import joblib
import pandas as pd
import streamlit as st


@st.cache_resource
def load_model():
    model = joblib.load("market_gri_model.pkl")
    return model


model = load_model()


FEATURES = [
    "Oil_Volatility",
    "VIX",
    "Gold_Volatility",
    "Bond_Spread",
    "Inflation",
    "USD_Index"
]


def predict_market_gri(feature_values):

    df = pd.DataFrame([feature_values])

    pred = model.predict_proba(df)[0][1]

    gri = pred * 100

    return round(gri, 2)

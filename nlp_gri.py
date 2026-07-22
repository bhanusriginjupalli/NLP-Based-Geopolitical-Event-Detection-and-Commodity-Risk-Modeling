import pandas as pd
import numpy as np

# ==========================================
# LOAD DATASETS
# ==========================================

classified_df = pd.read_csv("classified_news.csv")
sentiment_df = pd.read_csv("sentiment_results.csv")

print("\n===================================")
print("DATASETS LOADED")
print("===================================")

print("classified_news:", classified_df.shape)
print("sentiment_results:", sentiment_df.shape)

# ==========================================
# MERGE DATASETS (INDEX-BASED ASSUMPTION)
# ==========================================

df = classified_df.copy()

df["finbert_sentiment"] = sentiment_df["finbert_sentiment"]
df["sentiment_score"] = sentiment_df["sentiment_score"]
df["finbert_confidence"] = sentiment_df["finbert_confidence"]

# ==========================================
# EVENT WEIGHTS (DOMAIN-DRIVEN)
# ==========================================

event_weight_dict = {
    "Geopolitical Tension": 0.90,
    "Embargo": 0.95,
    "Civil Unrest": 0.85,
    "Supply Disruption": 0.80,
    "Production Cut": 0.75,
    "Production Increase": 0.45,
    "Market Volatility": 0.60
}

df["event_weight"] = df["event_type_pred"].map(event_weight_dict)
df["event_weight"] = df["event_weight"].fillna(0.50)

# ==========================================
# INTENSITY MULTIPLIER
# ==========================================

intensity_multiplier = {
    "INTENSIFIED": 1.5,
    "NEUTRAL": 1.0,
    "EASED": 0.8
}

df["intensity"] = (
    df["intensity"]
    .astype(str)
    .str.strip()
    .str.upper()
)

df["intensity_multiplier"] = df["intensity"].map(intensity_multiplier)
df["intensity_multiplier"] = df["intensity_multiplier"].fillna(1.0)

# ==========================================
# SENTIMENT PROCESSING
# ==========================================

df["abs_sentiment_score"] = df["sentiment_score"].abs()

# ==========================================
# NLP_GRI CORE FORMULA (PHASE 5A ENGINE)
# ==========================================

df["nlp_gri_raw"] = (
    (0.6 * df["abs_sentiment_score"] +
     0.4 * df["event_weight"])
    * df["intensity_multiplier"]
)

# ==========================================
# NORMALIZATION (0–100 SCALE)
# ==========================================

min_score = df["nlp_gri_raw"].min()
max_score = df["nlp_gri_raw"].max()

df["nlp_gri"] = (
    (df["nlp_gri_raw"] - min_score) /
    (max_score - min_score)
) * 100

df["nlp_gri"] = df["nlp_gri"].fillna(0)

# ==========================================
# RISK LABELING
# ==========================================


def assign_risk_level(score):
    if score < 33:
        return "LOW"
    elif score < 66:
        return "MODERATE"
    else:
        return "HIGH"


df["risk_level"] = df["nlp_gri"].apply(assign_risk_level)

# ==========================================
# ROUND VALUES
# ==========================================

df["nlp_gri"] = df["nlp_gri"].round(2)
df["nlp_gri_raw"] = df["nlp_gri_raw"].round(4)

# ==========================================
# SAVE OUTPUT (PHASE 5A OUTPUT)
# ==========================================

output_file = "nlp_gri_results.csv"
df.to_csv(output_file, index=False)

# ==========================================
# SUMMARY
# ==========================================

print("\n===================================")
print("PHASE 5A — NLP_GRI SUMMARY")
print("===================================")

print("\nRisk Level Distribution:")
print(df["risk_level"].value_counts())

print("\nAverage NLP_GRI Score:")
print(round(df["nlp_gri"].mean(), 2))

print("\nTop High-Risk Events:")
print(
    df[
        [
            "clean_text",
            "event_type_pred",
            "finbert_sentiment",
            "nlp_gri",
            "risk_level"
        ]
    ]
    .sort_values(by="nlp_gri", ascending=False)
    .head(10)
)

print(f"\nSaved as: {output_file}")

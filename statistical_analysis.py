import pandas as pd
import numpy as np
from scipy.stats import ttest_ind


def perform_statistical_analysis():

    # Load datasets
    market_df = pd.read_csv("market_gri_full.csv")
    nlp_df = pd.read_csv("nlp_gri_results.csv")

    # Clean NLP data
    nlp_df = nlp_df.dropna(subset=["nlp_gri"])
    nlp_df["nlp_gri"] = nlp_df["nlp_gri"].astype(float)

    # Define stress threshold
    threshold = market_df["Market_GRI"].quantile(0.70)

    # Create regimes
    market_df["Market_Regime"] = np.where(
        market_df["Market_GRI"] >= threshold,
        "High_Stress",
        "Normal"
    )

    # Count regime sizes
    high_count = len(
        market_df[
            market_df["Market_Regime"] == "High_Stress"
        ]
    )

    normal_count = len(
        market_df[
            market_df["Market_Regime"] == "Normal"
        ]
    )

    # Sample NLP scores
    high_nlp = nlp_df["nlp_gri"].sample(
        high_count,
        replace=True,
        random_state=42
    )

    normal_nlp = nlp_df["nlp_gri"].sample(
        normal_count,
        replace=True,
        random_state=42
    )

    # T-test
    t_stat, p_val = ttest_ind(
        high_nlp,
        normal_nlp
    )

    # Create dataframe for plotting
    plot_df = pd.DataFrame({
        "NLP_GRI": np.concatenate([
            high_nlp,
            normal_nlp
        ]),
        "Regime": (
            ["High_Stress"] * len(high_nlp)
            +
            ["Normal"] * len(normal_nlp)
        )
    })

    return plot_df, t_stat, p_val

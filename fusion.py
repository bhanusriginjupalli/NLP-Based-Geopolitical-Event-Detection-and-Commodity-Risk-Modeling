import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import ttest_ind
import pandas as pd
import numpy as np

df = pd.read_csv("market_gri_full.csv")
df["Date"] = pd.to_datetime(df["Date"])

threshold = df["Market_GRI"].quantile(0.70)

df["Market_Regime"] = np.where(
    df["Market_GRI"] >= threshold,
    "High_Stress",
    "Normal"
)
nlp_df = pd.read_csv("nlp_gri_results.csv")

nlp_df = nlp_df.dropna(subset=["nlp_gri"])
nlp_df["nlp_gri"] = nlp_df["nlp_gri"].astype(float)
high_nlp = nlp_df["nlp_gri"].sample(
    len(df[df["Market_Regime"] == "High_Stress"]),
    replace=True,
    random_state=42
)

normal_nlp = nlp_df["nlp_gri"].sample(
    len(df[df["Market_Regime"] == "Normal"]),
    replace=True,
    random_state=42
)

t_stat, p_val = ttest_ind(high_nlp, normal_nlp)

print("T-stat:", t_stat)
print("P-value:", p_val)


plot_df = pd.DataFrame({
    "NLP_GRI": np.concatenate([high_nlp, normal_nlp]),
    "Regime": ["High_Stress"]*len(high_nlp) + ["Normal"]*len(normal_nlp)
})

plt.figure(figsize=(8, 5))
sns.boxplot(x="Regime", y="NLP_GRI", data=plot_df)
plt.title("NLP Risk vs Market Stress Regimes")
plt.show()

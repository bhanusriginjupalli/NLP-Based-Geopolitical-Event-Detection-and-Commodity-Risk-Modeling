import pandas as pd

# =========================
# LOAD DATASET
# =========================

df = pd.read_csv("master_dataset.csv")

print("Original shape:", df.shape)

# =========================
# NORMALIZE TEXT COLUMNS
# =========================


def normalize_text(x):

    if pd.isna(x):
        return ""

    x = str(x).strip()

    # convert to uppercase
    x = x.upper()

    return x


# =========================
# CLEAN EVENT TYPES
# =========================

df["event_type"] = df["event_type"].apply(normalize_text)

# replace blank with NO_EVENT
df["event_type"] = df["event_type"].replace("", "NO_EVENT")

# =========================
# CLEAN POLARITY
# =========================

df["polarity"] = df["polarity"].apply(normalize_text)
df["polarity"] = df["polarity"].replace("", "NEUTRAL")

# =========================
# CLEAN INTENSITY
# =========================

df["intensity"] = df["intensity"].apply(normalize_text)
df["intensity"] = df["intensity"].replace("", "NEUTRAL")

# =========================
# REMOVE URL-ONLY ROWS
# =========================

df = df[
    ~df["sentence"].str.startswith("http", na=False)
]

# =========================
# REMOVE VERY SHORT SENTENCES
# =========================

df = df[
    df["sentence"].str.len() > 20
]

# =========================
# DROP DUPLICATES
# =========================

df.drop_duplicates(inplace=True)

# =========================
# SAVE CLEAN DATASET
# =========================

df.to_csv("cleaned_dataset.csv", index=False)

# =========================
# SUMMARY
# =========================

print("\n===================================")
print("CLEANED DATASET SUMMARY")
print("===================================")

print("\nFinal shape:", df.shape)

print("\nEvent types:")
print(df["event_type"].value_counts().head(20))

print("\nPolarity:")
print(df["polarity"].value_counts())

print("\nIntensity:")
print(df["intensity"].value_counts())

print("\nSaved as cleaned_dataset.csv")

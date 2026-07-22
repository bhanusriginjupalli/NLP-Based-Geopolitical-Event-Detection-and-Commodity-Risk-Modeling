import pandas as pd
import re
import nltk

# =========================
# DOWNLOAD NLTK RESOURCES
# =========================

nltk.download("stopwords")

# =========================
# LOAD DATASET
# =========================

df = pd.read_csv("master_dataset.csv")

print("\n===================================")
print("ORIGINAL DATASET")
print("===================================")

print("Original shape:", df.shape)

# =====================================================
# NORMALIZATION FUNCTION
# Handles:
# - NaN values
# - spaces
# - capitalization inconsistencies
# =====================================================


def normalize_label(x, default_value):

    if pd.isna(x):
        return default_value

    x = str(x).strip().upper()

    if x == "":
        return default_value

    return x

# =====================================================
# NORMALIZE EVENT TYPE
# =====================================================


df["event_type"] = df["event_type"].apply(
    lambda x: normalize_label(x, "NO_EVENT")
)

# =====================================================
# NORMALIZE POLARITY
# Handles:
# Positive / POSITIVE / positive
# Negative / NEGATIVE
# blank values
# =====================================================

df["polarity"] = df["polarity"].apply(
    lambda x: normalize_label(x, "NEUTRAL")
)

# =====================================================
# NORMALIZE INTENSITY
# Handles:
# Neutral / NEUTRAL
# Intensified / INTENSIFIED
# Eased / EASED
# blank values
# =====================================================

df["intensity"] = df["intensity"].apply(
    lambda x: normalize_label(x, "NEUTRAL")
)

# =====================================================
# TEXT CLEANING FUNCTION
# =====================================================


def clean_text(text):

    if pd.isna(text):
        return ""

    text = str(text)

    # ---------------------------------
    # LOWERCASE
    # ---------------------------------

    text = text.lower()

    # ---------------------------------
    # REMOVE URLS
    # ---------------------------------

    text = re.sub(r"http\S+", "", text)

    # ---------------------------------
    # REMOVE HTML TAGS
    # ---------------------------------

    text = re.sub(r"<.*?>", "", text)

    # ---------------------------------
    # REMOVE SPECIAL CHARACTERS
    # Keep alphabets/numbers/spaces
    # ---------------------------------

    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)

    # ---------------------------------
    # REMOVE EXTRA SPACES
    # ---------------------------------

    text = re.sub(r"\s+", " ", text).strip()

    return text

# =====================================================
# CREATE CLEAN TEXT COLUMN
# =====================================================


df["clean_text"] = df["sentence"].apply(clean_text)

# =====================================================
# REMOVE EMPTY TEXT ROWS
# =====================================================

df = df[
    df["clean_text"].str.strip() != ""
]

# =====================================================
# REMOVE URL-ONLY ROWS
# =====================================================

df = df[
    ~df["sentence"].str.startswith("http", na=False)
]

# =====================================================
# REMOVE VERY SHORT SENTENCES
# =====================================================

df = df[
    df["clean_text"].str.len() > 20
]

# =====================================================
# REMOVE DUPLICATES
# =====================================================

df.drop_duplicates(
    subset=["clean_text", "event_type"],
    inplace=True
)

# =====================================================
# SENTENCE LENGTH FEATURE
# =====================================================

df["text_length"] = df["clean_text"].apply(
    lambda x: len(x.split())
)

# =====================================================
# RESET INDEX
# =====================================================

df.reset_index(drop=True, inplace=True)

# =====================================================
# SAVE CLEANED DATASET
# =====================================================

output_file = "cleaned_dataset.csv"

df.to_csv(output_file, index=False)

# =====================================================
# SUMMARY
# =====================================================

print("\n===================================")
print("PREPROCESSING SUMMARY")
print("===================================")

print("\nFinal shape:", df.shape)

print("\n-----------------------------------")
print("COLUMNS")
print("-----------------------------------")

print(df.columns.tolist())

print("\n-----------------------------------")
print("TOP EVENT TYPES")
print("-----------------------------------")

print(df["event_type"].value_counts().head(20))

print("\n-----------------------------------")
print("POLARITY DISTRIBUTION")
print("-----------------------------------")

print(df["polarity"].value_counts())

print("\n-----------------------------------")
print("INTENSITY DISTRIBUTION")
print("-----------------------------------")

print(df["intensity"].value_counts())

print("\n-----------------------------------")
print("DATASET SPLITS")
print("-----------------------------------")

print(df["dataset_split"].value_counts())

print("\n-----------------------------------")
print("AVERAGE SENTENCE LENGTH")
print("-----------------------------------")

print(round(df["text_length"].mean(), 2))

print(f"\nCLEANED DATASET SAVED AS: {output_file}")

# =====================================================
# DATA PREVIEW
# =====================================================

print("\n===================================")
print("DATA PREVIEW")
print("===================================")

print(
    df[
        [
            "sentence",
            "clean_text",
            "event_type",
            "polarity",
            "intensity"
        ]
    ].head(10)
)

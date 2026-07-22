import os
import json
import glob
import pandas as pd
from tqdm import tqdm

# =========================================================
# DATASET ROOT
# =========================================================

DATASET_ROOT = "CrudeOilNews-Corpus/annotations"

# =========================================================
# STORE ALL ROWS
# =========================================================

all_rows = []

# =========================================================
# SAFE GET FUNCTION
# =========================================================


def safe_get(dictionary, key, default=None):

    if dictionary is None:
        return default

    return dictionary.get(key, default)

# =========================================================
# EXTRACT ENTITY INFORMATION
# =========================================================


def extract_entities(entity_mentions):

    entities = []

    if not entity_mentions:
        return entities

    for entity in entity_mentions:

        entity_data = {

            "entity_text": safe_get(entity, "text", ""),

            "entity_type":
                safe_get(entity, "entity-type", ""),

            "start":
                safe_get(entity, "start", None),

            "end":
                safe_get(entity, "end", None)
        }

        entities.append(entity_data)

    return entities

# =========================================================
# EXTRACT EVENT INFORMATION
# =========================================================


def extract_event_info(event_mentions):

    extracted_events = []

    if not event_mentions:
        return extracted_events

    for event in event_mentions:

        # -------------------------------------------------
        # EVENT TYPE
        # -------------------------------------------------

        event_type = safe_get(event, "event_type", "")

        # -------------------------------------------------
        # TRIGGER INFORMATION
        # -------------------------------------------------

        trigger_info = safe_get(event, "trigger", {})

        trigger_word = ""
        trigger_start = None
        trigger_end = None

        if isinstance(trigger_info, dict):

            trigger_word = (
                safe_get(trigger_info, "text")
                or safe_get(trigger_info, "trigger_word")
                or ""
            )

            trigger_start = safe_get(trigger_info, "start")
            trigger_end = safe_get(trigger_info, "end")

        # -------------------------------------------------
        # ARGUMENTS
        # -------------------------------------------------

        arguments = safe_get(event, "arguments", [])

        argument_roles = []

        if isinstance(arguments, list):

            for arg in arguments:

                role = safe_get(arg, "role", "")

                text = safe_get(arg, "text", "")

                argument_roles.append({

                    "role": role,
                    "text": text
                })

        # -------------------------------------------------
        # EVENT ATTRIBUTES
        # -------------------------------------------------

        polarity = safe_get(event, "polarity", "")
        modality = safe_get(event, "modality", "")
        intensity = safe_get(event, "intensity", "")

        # -------------------------------------------------
        # STORE EVENT
        # -------------------------------------------------

        extracted_events.append({

            "event_type": event_type,

            "trigger_word": trigger_word,
            "trigger_start": trigger_start,
            "trigger_end": trigger_end,

            "argument_roles": argument_roles,

            "polarity": polarity,
            "modality": modality,
            "intensity": intensity
        })

    return extracted_events

# =========================================================
# EXTRACT IMPORTANT FIELDS
# =========================================================


def extract_fields(item,
                   filepath,
                   source_folder,
                   dataset_split):

    # -----------------------------------------------------
    # BASIC SENTENCE INFORMATION
    # -----------------------------------------------------

    sentence_id = item.get("sentence_id", "")

    sentence = (
        item.get("sentence")
        or item.get("text")
        or item.get("content")
        or ""
    )

    words = item.get("words", [])

    pos_tags = item.get("pos-tags", [])

    lemmas = item.get("lemma", [])

    ner_tags = item.get("ner", [])

    dependency_parse = item.get("stanford-colcc", [])

    # -----------------------------------------------------
    # ENTITY EXTRACTION
    # -----------------------------------------------------

    entity_mentions = item.get(
        "golden-entity-mentions",
        []
    )

    entities = extract_entities(entity_mentions)

    # -----------------------------------------------------
    # EVENT EXTRACTION
    # -----------------------------------------------------

    event_mentions = item.get(
        "golden-event-mentions",
        []
    )

    extracted_events = extract_event_info(event_mentions)

    # -----------------------------------------------------
    # CASE: NO EVENTS FOUND
    # -----------------------------------------------------

    if not extracted_events:

        row = {

            "sentence_id": sentence_id,

            "sentence": sentence,

            "words":
                json.dumps(words),

            "pos_tags":
                json.dumps(pos_tags),

            "lemmas":
                json.dumps(lemmas),

            "ner_tags":
                json.dumps(ner_tags),

            "event_type": "",

            "trigger_word": "",
            "trigger_start": "",
            "trigger_end": "",

            "argument_roles": "",

            "polarity": "",
            "modality": "",
            "intensity": "",

            "entities":
                json.dumps(entities),

            "dependency_parse":
                json.dumps(dependency_parse),

            "source_folder":
                source_folder,

            "dataset_split":
                dataset_split,

            "file_path":
                filepath
        }

        return [row]

    # -----------------------------------------------------
    # CREATE ONE ROW PER EVENT
    # -----------------------------------------------------

    rows = []

    for event in extracted_events:

        row = {

            "sentence_id": sentence_id,

            "sentence": sentence,

            "words":
                json.dumps(words),

            "pos_tags":
                json.dumps(pos_tags),

            "lemmas":
                json.dumps(lemmas),

            "ner_tags":
                json.dumps(ner_tags),

            "event_type":
                event["event_type"],

            "trigger_word":
                event["trigger_word"],

            "trigger_start":
                event["trigger_start"],

            "trigger_end":
                event["trigger_end"],

            "argument_roles":
                json.dumps(event["argument_roles"]),

            "polarity":
                event["polarity"],

            "modality":
                event["modality"],

            "intensity":
                event["intensity"],

            "entities":
                json.dumps(entities),

            "dependency_parse":
                json.dumps(dependency_parse),

            "source_folder":
                source_folder,

            "dataset_split":
                dataset_split,

            "file_path":
                filepath
        }

        rows.append(row)

    return rows

# =========================================================
# PARSE ONE JSON FILE
# =========================================================


def parse_json_file(filepath,
                    source_folder,
                    dataset_split):

    try:

        with open(filepath,
                  "r",
                  encoding="utf-8") as f:

            data = json.load(f)

    except Exception as e:

        print(f"Error reading {filepath}: {e}")

        return []

    file_rows = []

    # -----------------------------------------------------
    # CASE 1: JSON IS A LIST
    # -----------------------------------------------------

    if isinstance(data, list):

        for item in data:

            extracted_rows = extract_fields(
                item,
                filepath,
                source_folder,
                dataset_split
            )

            file_rows.extend(extracted_rows)

    # -----------------------------------------------------
    # CASE 2: JSON IS A DICTIONARY
    # -----------------------------------------------------

    elif isinstance(data, dict):

        extracted_rows = extract_fields(
            data,
            filepath,
            source_folder,
            dataset_split
        )

        file_rows.extend(extracted_rows)

    return file_rows

# =========================================================
# FIND ALL JSON FILES
# =========================================================


json_files = glob.glob(

    os.path.join(
        DATASET_ROOT,
        "**",
        "*.json"
    ),

    recursive=True
)

print("\n===================================")
print(f"TOTAL JSON FILES FOUND: {len(json_files)}")
print("===================================\n")

# =========================================================
# PARSE ALL FILES
# =========================================================

for filepath in tqdm(json_files):

    # -----------------------------------------------------
    # DETECT SOURCE FOLDER
    # -----------------------------------------------------

    path_parts = filepath.split(os.sep)

    if "Test Set_ADJ" in path_parts:

        source_folder = "Test Set_ADJ"

    elif "Gold-standard" in path_parts:

        source_folder = "Gold-standard"

    elif "Augmented" in path_parts:

        source_folder = "Augmented"

    elif "Active Learning" in path_parts:

        source_folder = "Active Learning"

    else:

        source_folder = "unknown"

    # -----------------------------------------------------
    # DETECT DATASET SPLIT
    # -----------------------------------------------------

    if source_folder in [
        "Augmented",
        "Active Learning"
    ]:

        dataset_split = "train"

    elif source_folder == "Gold-standard":

        dataset_split = "validation"

    elif source_folder == "Test Set_ADJ":

        dataset_split = "test"

    else:

        dataset_split = "unknown"

    # -----------------------------------------------------
    # PARSE FILE
    # -----------------------------------------------------

    rows = parse_json_file(
        filepath,
        source_folder,
        dataset_split
    )

    all_rows.extend(rows)

# =========================================================
# CREATE DATAFRAME
# =========================================================

df = pd.DataFrame(all_rows)

# =========================================================
# BASIC CLEANING
# =========================================================

df.drop_duplicates(inplace=True)

df["sentence"] = df["sentence"].astype(str)

# remove empty rows
df = df[df["sentence"].str.strip() != ""]

# =========================================================
# OPTIONAL LABEL CLEANING
# =========================================================

df["event_type"] = (
    df["event_type"]
    .astype(str)
    .str.strip()
)

df["polarity"] = (
    df["polarity"]
    .astype(str)
    .str.strip()
)

df["intensity"] = (
    df["intensity"]
    .astype(str)
    .str.strip()
)

# =========================================================
# SAVE CSV
# =========================================================

output_file = "master_dataset.csv"

df.to_csv(output_file, index=False)

# =========================================================
# SUMMARY
# =========================================================

print("\n===================================")
print("DATASET SUMMARY")
print("===================================\n")

print(f"Total rows: {len(df)}")

print("\n-----------------------------------")
print("COLUMNS")
print("-----------------------------------")

print(df.columns.tolist())

print("\n-----------------------------------")
print("SOURCE DISTRIBUTION")
print("-----------------------------------")

print(df["source_folder"].value_counts())

print("\n-----------------------------------")
print("DATASET SPLITS")
print("-----------------------------------")

print(df["dataset_split"].value_counts())

print("\n-----------------------------------")
print("TOP EVENT TYPES")
print("-----------------------------------")

print(df["event_type"].value_counts().head(20))

print("\n-----------------------------------")
print("TOP POLARITY VALUES")
print("-----------------------------------")

print(df["polarity"].value_counts())

print("\n-----------------------------------")
print("TOP INTENSITY VALUES")
print("-----------------------------------")

print(df["intensity"].value_counts())

print(f"\nCSV SAVED AS: {output_file}")

# =========================================================
# PREVIEW
# =========================================================

print("\n===================================")
print("DATA PREVIEW")
print("===================================\n")

preview_columns = [

    "sentence",
    "event_type",
    "trigger_word",
    "polarity",
    "intensity",
    "source_folder",
    "dataset_split"
]

print(df[preview_columns].head(10))

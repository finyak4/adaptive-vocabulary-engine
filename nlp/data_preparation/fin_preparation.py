"""
Stage 1 Data Preparation:
Merges CEFR word lists (en_m3 and Oxford 5k), normalizes parts of speech,
attaches SUBTLEX-US Zipf frequencies, and exports `data_ready/fin.csv`.
"""

import logging
from pathlib import Path

import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
DATA_USED_DIR = BASE_DIR / "data_used"
DATA_READY_DIR = BASE_DIR.parent / "data_ready"

logger.info("Loading en_m3.csv from %s", DATA_USED_DIR)
df1 = pd.read_csv(DATA_USED_DIR / "en_m3.csv")
cefr_map = {
    "“A1”": 1.0,
    "“A2”": 2.0,
    "“B1”": 3.0,
    "“B2”": 4.0,
    "“C1”": 5.0,
    "“C2”": 6.0,
}
df1["level"] = df1["CEFR"].map(cefr_map)
df1 = df1.drop("CEFR", axis=1)
df1 = df1.drop("Points", axis=1)
df1["pos"] = df1["Part of Speech"].str.strip().str.lower()
df1 = df1.drop("Part of Speech", axis=1)
logger.info("Loaded en_m3 (%d rows), unique POS: %s", len(df1), df1["pos"].unique())

logger.info("Loading oxford-5k.csv from %s", DATA_USED_DIR)
df2 = pd.read_csv(DATA_USED_DIR / "oxford-5k.csv")
df2 = df2.drop(columns=["definition_url", "voice_url"])
cefr_map2 = {"a1": 1.0, "a2": 2.0, "b1": 3.0, "b2": 4.0, "c1": 5.0, "c2": 6.0}
df2["level"] = df2["level"].map(cefr_map2)
logger.info("Loaded oxford-5k (%d rows), unique POS: %s", len(df2), df2["pos"].unique())

pos_mapping = {
    "verb": "verb",
    "auxiliary verb": "verb",
    "linking verb": "verb",
    "modal verb": "verb",
    "noun": "noun",
    "adjective": "adjective",
    "adverb": "adverb",
    "preposition": "preposition",
    "conjunction": "conjunction",
    "pronoun": "pronoun",
    "determiner": "determiner",
    "indefinite article": "determiner",
    "definite article": "determiner",
    "number": "number",
    "ordinal number": "number",
    "exclamation": "exclamation",
}

df1["pos_clean"] = df1["pos"].map(pos_mapping)
df2["pos_clean"] = df2["pos"].map(pos_mapping)

df1_clean = df1.dropna(subset=["pos_clean"])
df2_clean = df2.dropna(subset=["pos_clean"])

df_merged = pd.concat([df1_clean, df2_clean], ignore_index=True)

# Group by clean POS and take the maximum CEFR level
df_final = df_merged.groupby(["word", "pos_clean"], as_index=False)["level"].max()

subtlex = pd.read_csv(DATA_USED_DIR / "subtlex_us.csv")
subtlex["Word"] = subtlex["Word"].astype(str).str.strip().str.lower()
df_final["word"] = df_final["word"].astype(str).str.strip().str.lower()

df_final = df_final.merge(
    subtlex[["Word", "Zipf-value"]], left_on="word", right_on="Word", how="left"
)

df_final = df_final.drop(columns=["Word"]).rename(columns={"Zipf-value": "zipf_freq"})
df_final = df_final.dropna(subset=["level", "zipf_freq"])

output_path = DATA_READY_DIR / "fin.csv"
df_final.to_csv(output_path, index=False)
logger.info("Saved %d cleaned vocabulary rows to %s", len(df_final), output_path)

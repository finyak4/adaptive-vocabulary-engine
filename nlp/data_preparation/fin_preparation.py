from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_USED_DIR = BASE_DIR / "data_used"
DATA_READY_DIR = BASE_DIR.parent / "data_ready"

# 1. Read the Excel file
# The engine='openpyxl' argument is often inferred, but good practice to include
# df = pd.read_excel(DATA_USED_DIR / 'en_m3.xls', engine='openpyxl')
# df = pd.read_excel(DATA_USED_DIR / 'en_m3.xls', engine='xlrd')

# df.to_csv(DATA_USED_DIR / 'test12.csv', index=False)

# df = pd.read_csv(DATA_USED_DIR / "journal.pone.csv")
# print(df.head(10))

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
print(df1.head())
print(df1["pos"].unique())

print("--------------------------")

df2 = pd.read_csv(DATA_USED_DIR / "oxford-5k.csv")
df2 = df2.drop(columns=["definition_url", "voice_url"])
cefr_map2 = {"a1": 1.0, "a2": 2.0, "b1": 3.0, "b2": 4.0, "c1": 5.0, "c2": 6.0}
df2["level"] = df2["level"].map(cefr_map2)
print(df2.head())
print(df2["pos"].unique())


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

# Apply the map (anything not in the dictionary, like 'abbreviation' or 'infinitive marker', becomes NaN)
df1["pos_clean"] = df1["pos"].map(pos_mapping)
df2["pos_clean"] = df2["pos"].map(pos_mapping)

df1_clean = df1.dropna(subset=["pos_clean"])
df2_clean = df2.dropna(subset=["pos_clean"])

df_merged = pd.concat([df1_clean, df2_clean], ignore_index=True)

# Group by the clean POS and take the max level
df_final = df_merged.groupby(["word", "pos_clean"], as_index=False)["level"].max()

subtlex = pd.read_csv(DATA_USED_DIR / "subtlex_us.csv")
subtlex["Word"] = subtlex["Word"].astype(str).str.strip().str.lower()
df_final["word"] = df_final["word"].astype(str).str.strip().str.lower()
# Pull the precise frequencies onto your clean 8k list
df_final = df_final.merge(
    subtlex[["Word", "Zipf-value"]], left_on="word", right_on="Word", how="left"
)

# 3. Clean up columns
df_final = df_final.drop(columns=["Word"]).rename(columns={"Zipf-value": "zipf_freq"})

df_final = df_final.dropna(subset=["zipf_freq"])
# print(df_final['zipf_freq'])
df_final.to_csv(DATA_READY_DIR / "fin.csv", index=False)

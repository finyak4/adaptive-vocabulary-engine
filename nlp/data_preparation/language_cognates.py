from pathlib import Path

import Levenshtein
import nltk
import pandas as pd
from nltk.corpus import wordnet as wn
from tqdm import tqdm
from unidecode import unidecode
from wordfreq import top_n_list

BASE_DIR = Path(__file__).resolve().parent
DATA_READY_DIR = BASE_DIR.parent / "data_ready"

# Download multilingual wordnet once (takes ~3 seconds)
nltk.download("wordnet", quiet=True)
nltk.download("omw-2.0", quiet=True)
nltk.download("omw-1.4", quiet=True)

df = pd.read_csv(DATA_READY_DIR / "fin_with_domains_v2.csv")

# Map clean column names -> (omw_code_or_None, wordfreq_2letter_code)
LANGUAGES = {
    "cog_pl": ("pol", "pl"),  # Polish
    "cog_es": ("spa", "es"),  # Spanish
    "cog_fr": ("fra", "fr"),  # French
    "cog_de": (None, "de"),  # German (uses wordfreq vocabulary matching)
    "cog_it": ("ita", "it"),  # Italian
    "cog_pt": ("por", "pt"),  # Portuguese
    "cog_nl": ("nld", "nl"),  # Dutch
    "cog_sv": ("swe", "sv"),  # Swedish
    "cog_uk": (None, "uk"),  # Ukrainian (unidecode transliterates Cyrillic!)
    "cog_ru": (None, "ru"),  # Russian (unidecode transliterates Cyrillic!)
    "cog_cs": (None, "cs"),  # Czech
    "cog_tr": (None, "tr"),  # Turkish (catches French/English loanwords)
}

POS_MAP = {"noun": wn.NOUN, "verb": wn.VERB, "adjective": wn.ADJ, "adverb": wn.ADV}

# 1. Pre-load and index top 25,000 words per language by (first_letter, length) for instant lookup
print("Indexing foreign vocabularies from wordfreq...")
wf_index = {}
for col, (_, wf_code) in LANGUAGES.items():
    raw_words = top_n_list(wf_code, 25000)
    buckets = {}
    for w in raw_words:
        clean_w = unidecode(w).lower().strip()
        if len(clean_w) >= 4 and clean_w.isalpha():
            # Index by first letter so we only compare words starting with the same letter (or k/c)
            buckets.setdefault(clean_w[0], []).append(clean_w)
    wf_index[col] = buckets


# 2. Score each word in fin.csv across all languages
def compute_cognates_for_row(word, pos_clean):
    eng = unidecode(str(word)).lower().strip()
    # Never give cognate boosts to 1-3 letter words (too many random false positives)
    if len(eng) <= 3:
        return {col: 0.0 for col in LANGUAGES}

    wn_pos = POS_MAP.get(str(pos_clean).lower())
    synsets = wn.synsets(str(word), pos=wn_pos)[:2] if wn_pos else []

    scores = {}
    for col, (omw_code, _) in LANGUAGES.items():
        best_sim = 0.0

        # TIER 1: Exact meaning + form check via Open Multilingual WordNet
        if omw_code and synsets:
            foreign_lemmas = {
                unidecode(lemma.name()).lower().replace("_", " ")
                for s in synsets
                for lemma in s.lemmas(lang=omw_code)
            }
            if foreign_lemmas:
                best_sim = max(Levenshtein.ratio(eng, fw) for fw in foreign_lemmas)

        # TIER 2: Orthographic check for languages not in OMW or longer international words (len >= 5)
        if best_sim < 0.65 and len(eng) >= 5:
            # Check buckets starting with same first letter (plus 'k' if English starts with 'c', e.g., 'culture' -> 'kultura')
            first_chars = {eng[0]}
            if eng[0] == "c":
                first_chars.add("k")
            elif eng[0] == "p" and eng.startswith("ph"):
                first_chars.add("f")  # 'philosophy' -> 'filozofia'

            candidates = [
                fw
                for ch in first_chars
                for fw in wf_index[col].get(ch, [])
                if abs(len(fw) - len(eng)) <= 3
            ]
            if candidates:
                wf_sim = max(Levenshtein.ratio(eng, fw) for fw in candidates)
                # Require higher threshold (0.72) when matching without WordNet synset verification
                if wf_sim >= 0.72:
                    best_sim = max(best_sim, wf_sim)

        # Threshold: zero out anything below 0.60 so non-cognates stay cleanly at 0.0
        scores[col] = round(best_sim, 4) if best_sim >= 0.60 else 0.0

    return scores


print("Computing cognate scores for 7,900 words...")
cognate_rows = [
    compute_cognates_for_row(w, p)
    for w, p in tqdm(zip(df["word"], df["pos_clean"]), total=len(df))
]

cog_df = pd.DataFrame(cognate_rows, index=df.index)
df_final = pd.concat([df, cog_df], axis=1)

# Flag words that have NO cognates across any language for your 15-click pure calibration test
df_final["is_calibration_safe"] = (cog_df.max(axis=1) == 0.0).astype(int)

df_final.to_csv(DATA_READY_DIR / "fin_master_complete.csv", index=False)
print(
    "Done! Master file saved. Calibration-safe words:",
    df_final["is_calibration_safe"].sum(),
)

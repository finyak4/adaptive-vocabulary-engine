"""
Stage 3 Data Preparation:
Computes cross-lingual cognate similarity scores across 12 languages using
Open Multilingual WordNet (Tier 1) and transliterated `wordfreq` top-25k
orthographic matching (Tier 2). Outputs `data_ready/fin_master_complete.csv`.
"""

import logging
from pathlib import Path

import Levenshtein
import nltk
import pandas as pd
from nltk.corpus import wordnet as wn
from tqdm import tqdm
from unidecode import unidecode
from wordfreq import top_n_list

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
DATA_READY_DIR = BASE_DIR.parent / "data_ready"

nltk.download("wordnet", quiet=True)
nltk.download("omw-2.0", quiet=True)
nltk.download("omw-1.4", quiet=True)

df = pd.read_csv(DATA_READY_DIR / "fin_with_domains_v2.csv")

LANGUAGES = {
    "cog_pl": ("pol", "pl"),  # Polish
    "cog_es": ("spa", "es"),  # Spanish
    "cog_fr": ("fra", "fr"),  # French
    "cog_de": (None, "de"),  # German
    "cog_it": ("ita", "it"),  # Italian
    "cog_pt": ("por", "pt"),  # Portuguese
    "cog_nl": ("nld", "nl"),  # Dutch
    "cog_sv": ("swe", "sv"),  # Swedish
    "cog_uk": (None, "uk"),  # Ukrainian
    "cog_ru": (None, "ru"),  # Russian
    "cog_cs": (None, "cs"),  # Czech
    "cog_tr": (None, "tr"),  # Turkish
}

POS_MAP = {"noun": wn.NOUN, "verb": wn.VERB, "adjective": wn.ADJ, "adverb": wn.ADV}

logger.info("Indexing top-25k foreign vocabularies from wordfreq...")
wf_index: dict[str, dict[str, list[str]]] = {}
for col, (_, wf_code) in LANGUAGES.items():
    raw_words = top_n_list(wf_code, 25000)
    buckets: dict[str, list[str]] = {}
    for w in raw_words:
        clean_w = unidecode(w).lower().strip()
        if len(clean_w) >= 4 and clean_w.isalpha():
            buckets.setdefault(clean_w[0], []).append(clean_w)
    wf_index[col] = buckets


def compute_cognates_for_row(word: str, pos_clean: str) -> dict[str, float]:
    """
    Compute cognate Levenshtein ratio in [0.0, 1.0] across all 12 supported
    languages for a single English `(word, pos_clean)` entry.
    """
    eng = unidecode(str(word)).lower().strip()
    if len(eng) <= 3:
        return {col: 0.0 for col in LANGUAGES}

    wn_pos = POS_MAP.get(str(pos_clean).lower())
    synsets = wn.synsets(str(word), pos=wn_pos)[:2] if wn_pos else []

    scores: dict[str, float] = {}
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

        # TIER 2: Orthographic check for languages not in OMW or longer international words
        if best_sim < 0.65 and len(eng) >= 5:
            first_chars = {eng[0]}
            if eng[0] == "c":
                first_chars.add("k")
            elif eng[0] == "p" and eng.startswith("ph"):
                first_chars.add("f")

            candidates = [
                fw
                for ch in first_chars
                for fw in wf_index[col].get(ch, [])
                if abs(len(fw) - len(eng)) <= 3
            ]
            if candidates:
                wf_sim = max(Levenshtein.ratio(eng, fw) for fw in candidates)
                if wf_sim >= 0.72:
                    best_sim = max(best_sim, wf_sim)

        scores[col] = round(best_sim, 4) if best_sim >= 0.60 else 0.0

    return scores


logger.info("Computing cognate scores for %d words...", len(df))
cognate_rows = [
    compute_cognates_for_row(w, p)
    for w, p in tqdm(zip(df["word"], df["pos_clean"]), total=len(df))
]

cog_df = pd.DataFrame(cognate_rows, index=df.index)
df_final = pd.concat([df, cog_df], axis=1)

df_final["is_calibration_safe"] = (cog_df.max(axis=1) == 0.0).astype(int)

output_path = DATA_READY_DIR / "fin_master_complete.csv"
df_final.to_csv(output_path, index=False)
logger.info(
    "Master file saved to %s. Calibration-safe words: %d",
    output_path,
    int(df_final["is_calibration_safe"].sum()),
)

"""
Stage 2 Data Preparation:
Enriches words with WordNet synset definitions, encodes them with
SentenceTransformer (`all-MiniLM-L6-v2`), computes max-pooled similarity
across 20 semantic domains, and outputs `data_ready/fin_with_domains_v2.csv`.
"""

import logging
from pathlib import Path

import nltk
import numpy as np
import pandas as pd
from nltk.corpus import wordnet as wn
from sentence_transformers import SentenceTransformer

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
DATA_READY_DIR = BASE_DIR.parent / "data_ready"

nltk.download("wordnet", quiet=True)

input_path = DATA_READY_DIR / "fin_with_b.csv"
logger.info("Loading vocabulary with base IRT difficulty from %s", input_path)
df = pd.read_csv(input_path)

POS_MAP = {"noun": wn.NOUN, "verb": wn.VERB, "adjective": wn.ADJ, "adverb": wn.ADV}


def get_enriched_word_text(word: str, pos_clean: str) -> str:
    """
    Combine a word with up to 2 WordNet synset definitions matching its part of
    speech so polysemous words hit their relevant semantic domains.
    """
    wn_pos = POS_MAP.get(str(pos_clean).lower(), None)
    synsets = wn.synsets(str(word), pos=wn_pos) if wn_pos else wn.synsets(str(word))
    if not synsets:
        return str(word)
    defs = "; ".join([s.definition() for s in synsets[:2]])
    return f"{word}: {defs}"


word_texts = [
    get_enriched_word_text(w, p) for w, p in zip(df["word"], df["pos_clean"])
]

DOMAINS = {
    "dom_it_cs": [
        "computer programming",
        "software engineering",
        "algorithm and data structures",
        "database and SQL",
        "computer network and cybersecurity",
        "artificial intelligence",
        "computer hardware",
    ],
    "dom_finance_econ": [
        "banking and finance",
        "stock market investment",
        "macroeconomics and inflation",
        "accounting and auditing",
        "taxation and fiscal policy",
        "commerce and trade",
    ],
    "dom_business_mgmt": [
        "corporate management",
        "marketing and advertising",
        "entrepreneurship and startups",
        "supply chain logistics",
        "human resources",
        "sales negotiation",
    ],
    "dom_medicine_health": [
        "clinical medicine and doctors",
        "hospital surgery",
        "disease and pathology",
        "human anatomy",
        "pharmacology and drugs",
        "medical symptoms and therapy",
    ],
    "dom_biology_nature": [
        "cell biology and genetics",
        "ecology and ecosystems",
        "evolution and organisms",
        "botany and plants",
        "zoology and wild animals",
        "marine biology",
    ],
    "dom_physics_engineering": [
        "quantum and classical physics",
        "mechanical engineering",
        "electricity and magnetism",
        "thermodynamics and energy",
        "optics and waves",
        "aerospace and robotics",
    ],
    "dom_chemistry": [
        "chemical reactions",
        "molecules and atoms",
        "acids and bases",
        "organic chemistry laboratory",
        "periodic table elements",
        "polymers and compounds",
    ],
    "dom_mathematics": [
        "mathematics and arithmetic",
        "linear algebra and matrix",
        "calculus and equations",
        "geometry and trigonometry",
        "statistics and probability",
        "mathematical logic and theorems",
    ],
    "dom_law_politics": [
        "courtroom law and litigation",
        "constitution and legislation",
        "government and politics",
        "international diplomacy",
        "criminal justice and police",
    ],
    "dom_history_war": [
        "ancient history and archaeology",
        "kings, empires, and monarchy",
        "military warfare and battles",
        "weapons and soldiers",
        "historical revolutions",
    ],
    "dom_psychology_soc": [
        "human psychology and cognition",
        "mental health and therapy",
        "emotions and personality",
        "sociology and society",
        "cultural anthropology",
    ],
    "dom_philosophy_rel": [
        "philosophy and ethics",
        "metaphysics and epistemology",
        "religion and theology",
        "spirituality and faith",
        "morality and rituals",
    ],
    "dom_literature_arts": [
        "literature, novels, and poetry",
        "theater and drama",
        "painting and sculpture",
        "architecture and design",
        "art criticism",
    ],
    "dom_music_film": [
        "musical instruments and orchestra",
        "singing, melody, and concerts",
        "cinema and filmmaking",
        "acting and television",
        "photography",
    ],
    "dom_scifi_fantasy": [
        "science fiction and space travel",
        "aliens, planets, and galaxies",
        "futuristic technology",
        "fantasy magic and wizards",
        "mythology, dragons, and monsters",
    ],
    "dom_travel_geog": [
        "travel, tourism, and hotels",
        "aviation and airports",
        "world geography and continents",
        "mountains, rivers, and oceans",
        "weather and climate",
    ],
    "dom_food_culinary": [
        "cooking and culinary arts",
        "food ingredients and nutrition",
        "baking and desserts",
        "restaurants and beverages",
        "farming and agriculture",
    ],
    "dom_sports_fitness": [
        "sports tournaments and stadiums",
        "athletics and physical fitness",
        "team ball games",
        "martial arts and combat sports",
        "coaching and championship",
    ],
    "dom_environment": [
        "climate change and global warming",
        "renewable energy and sustainability",
        "pollution and recycling",
        "environmental conservation",
        "geology and natural disasters",
    ],
    "dom_education_ling": [
        "school and university education",
        "teaching and pedagogy",
        "linguistics and grammar",
        "academic research",
        "reading and literacy",
    ],
}

logger.info("Encoding %d enriched word texts with all-MiniLM-L6-v2...", len(word_texts))
model = SentenceTransformer("all-MiniLM-L6-v2")
W_emb = model.encode(word_texts, normalize_embeddings=True, show_progress_bar=True)

for dom_col, phrases in DOMAINS.items():
    P_emb = model.encode(phrases, normalize_embeddings=True)
    sub_sims = W_emb @ P_emb.T
    max_sim = sub_sims.max(axis=1)
    cleaned = np.where(
        max_sim >= 0.35,
        np.clip((max_sim - 0.35) / 0.40, 0.0, 1.0),
        0.0,
    )
    df[dom_col] = np.round(cleaned, 4)

output_path = DATA_READY_DIR / "fin_with_domains_v2.csv"
df.to_csv(output_path, index=False)
logger.info(
    "Saved domain-enriched vocabulary to %s. Max domain scores:\n%s",
    output_path,
    df[list(DOMAINS.keys())].max(),
)

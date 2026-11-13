# from pathlib import Path
# import numpy as np
# import pandas as pd
# from sentence_transformers import SentenceTransformer

# BASE_DIR = Path(__file__).resolve().parent
# ROOT_DIR = BASE_DIR.parent
# DATA_READY_DIR = ROOT_DIR / "data_ready"

# df = pd.read_csv(DATA_READY_DIR / "fin_with_b.csv")

# # A) Domain Matrix (7900 x 384) @ (384 x K)
# model = SentenceTransformer("all-MiniLM-L6-v2")
# word_inputs = [f"{w} ({p})" for w, p in zip(df['word'], df['pos_clean'])]
# W = model.encode(word_inputs, normalize_embeddings=True)


# np.save(ROOT_DIR / "W_embeddings.npy", W)

# W = np.load(ROOT_DIR / "W_embeddings.npy")

# print(W.shape)

from pathlib import Path

import nltk
import numpy as np
import pandas as pd
from nltk.corpus import wordnet as wn
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parent
DATA_READY_DIR = BASE_DIR.parent / "data_ready"

# Download WordNet locally once (takes 2 seconds)
nltk.download("wordnet", quiet=True)

df = pd.read_csv(DATA_READY_DIR / "fin_with_b.csv")

# 1. Enrich each word with its WordNet definitions (up to 2 senses so polysemous words like 'matrix' or 'java' cover all meanings)
POS_MAP = {"noun": wn.NOUN, "verb": wn.VERB, "adjective": wn.ADJ, "adverb": wn.ADV}


def get_enriched_word_text(word, pos_clean):
    wn_pos = POS_MAP.get(str(pos_clean).lower(), None)
    synsets = wn.synsets(str(word), pos=wn_pos) if wn_pos else wn.synsets(str(word))
    if not synsets:
        return str(word)
    # Combine the top 2 definitions so words with multiple meanings (e.g. 'matrix', 'bug', 'cell') hit their technical domains
    defs = "; ".join([s.definition() for s in synsets[:2]])
    return f"{word}: {defs}"


word_texts = [get_enriched_word_text(w, p) for w, p in zip(df["word"], df["pos_clean"])]

# 2. Define Domains as LISTS of distinct anchor phrases (Not one blurry string!)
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

model = SentenceTransformer("all-MiniLM-L6-v2")

# 3. Encode enriched words -> (7917, 384)
W_emb = model.encode(word_texts, normalize_embeddings=True, show_progress_bar=True)

# 4. For each domain, encode its list of sub-phrases and take the MAX similarity per word
for dom_col, phrases in DOMAINS.items():
    P_emb = model.encode(phrases, normalize_embeddings=True)  # Shape: (K, 384)

    # Dot product of all words against all K phrases in this domain -> (7917, K)
    sub_sims = W_emb @ P_emb.T

    # Max-pool across the K phrases so a word only needs to match ONE sub-field (e.g., linear algebra)
    max_sim = sub_sims.max(axis=1)

    # Clamp noise below 0.35 to 0.0, and rescale [0.35, 0.75] -> [0.0, 1.0] for clean LLTM weights
    cleaned = np.where(max_sim >= 0.35, np.clip((max_sim - 0.35) / 0.40, 0.0, 1.0), 0.0)
    df[dom_col] = np.round(cleaned, 4)

df.to_csv(DATA_READY_DIR / "fin_with_domains_v2.csv", index=False)
print(df[list(DOMAINS.keys())].max())

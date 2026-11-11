# NLP Reading & Adaptive Vocabulary Profiler

Tools and data pipeline for adaptive English vocabulary profiling using Item Response Theory (1PL IRT / LLTM), domain embeddings, and cross-lingual cognate scoring.

## Project Structure

```text
nlp_reading/
├── data_preparation/
│   ├── data_general/            # General word and POS tag reference tables
│   ├── data_used/               # Raw CEFR vocabulary lists (Oxford 5k, en_m3)
│   ├── fin_preparation.py       # Merges CEFR lists, cleans POS tags, attaches Zipf frequencies
│   ├── embed.py                 # Computes semantic domain similarity scores via SentenceTransformers + WordNet
│   └── language_cognates.py     # Computes cognate similarity scores across 12 languages (OMW + wordfreq)
├── data_ready/
│   ├── fin.csv                  # Base cleaned vocabulary with CEFR levels & Zipf frequencies
│   ├── fin_with_b.csv           # Vocabulary with base IRT difficulty parameter (b_base)
│   ├── fin_with_domains_v2.csv  # Vocabulary enriched with 20 semantic domain weights
│   └── fin_master_complete.csv  # Complete dataset with domain weights, 12-language cognate scores & calibration flags
├── prototype_IRT.py             # AdaptiveVocabProfiler (1PL IRT + LLTM personalized probability model)
├── nlp_logic_test.py            # SpaCy vocabulary/phrasal-verb extraction & cognate/frequency sandbox
├── W_embeddings.npy             # Cached word embedding matrix
└── requirements.txt             # Python dependencies
```

## Setup

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```


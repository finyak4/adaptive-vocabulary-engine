# NLP Reading & Adaptive Vocabulary Priming

Full-stack web application and NLP pipeline for adaptive English vocabulary profiling and pre-reading vocabulary priming using **1PL Item Response Theory (IRT)**, **Linear Logistic Test Modeling (LLTM)**, **SentenceTransformer domain embeddings**, and **cross-lingual cognate scoring**.

---

## Project Architecture

```text
nlp_reading/
├── back_end/
│   ├── config/
│   │   ├── settings.py                  # Django, DRF, SimpleJWT, PostgreSQL & LOGGING settings
│   │   └── urls.py                      # Root URL router serving frontend & API routes
│   ├── core/
│   │   ├── management/commands/
│   │   │   └── load_lexicon.py          # Bulk-imports fin_master_complete.csv into LexiconWord
│   │   ├── views/
│   │   │   ├── auth.py                  # RegisterView & LogoutView (refresh token blacklisting)
│   │   │   ├── users.py                 # UserProfileView (GET/PATCH learner preferences)
│   │   │   └── irt.py                   # Redis-backed CAT loop & LLTM vocabulary seeding
│   │   ├── models.py                    # User, LexiconWord (~7,900 lemmas), and UserWord models
│   │   ├── serializers.py               # Registration & profile validation (12 langs, 20 domains)
│   │   ├── urls.py                      # /api/* authentication, profile, and IRT endpoints
│   │   └── tests.py                     # Automated unit & integration tests for Auth and IRT APIs
│   ├── reading/                         # Dedicated app for reading passages & vocabulary priming
│   └── manage.py
├── front_end/
│   ├── index.html                       # Single-page UI (Workspace, IRT Calibration Test, Auth)
│   ├── styles.css                       # Responsive card-based stylesheet
│   └── app.js                           # Vanilla JS SPA router, JWT auto-refresh, and CAT client
├── nlp/
│   ├── data_preparation/
│   │   ├── fin_preparation.py           # Merges CEFR lists, normalizes POS, adds SUBTLEX Zipf freq
│   │   ├── embed.py                     # WordNet + all-MiniLM-L6-v2 similarity across 20 domains
│   │   └── language_cognates.py         # OMW + wordfreq cognate scoring across 12 languages
│   ├── data_ready/
│   │   └── fin_master_complete.csv      # Complete master vocabulary dataset
│   ├── prototype_IRT.py                 # Offline 1PL IRT + LLTM prototype
│   └── nlp_logic_test.py                # SpaCy dependency-based phrasal verb & lemma extractor
├── pyproject.toml                       # MyPy, Django-Stubs, and Ruff configuration
├── .pre-commit-config.yaml              # Pre-commit hooks (Ruff, MyPy, Bandit, whitespace checks)
└── requirements.txt
```

---

## Psychometric Model (1PL IRT + LLTM)

1. **Pure Calibration Phase (CAT)**:
   * Selects unbiased calibration words (`cog_<lang> == 0.0` and `dom_<domain> <= 0.10`) whose base difficulty $b_{\text{base}}$ is closest to the user's current ability estimate $\theta$ (**Maximum Fisher Information**).
   * After each response $y_i \in \{0, 1\}$, updates $\theta$:
     $$P(\text{known}) = \frac{1}{1 + e^{-(\theta - b_{\text{base}})}}, \quad \theta_{\text{new}} = \text{clip}\!\left(\theta + \eta_t (y_i - P),\ -3.0,\ 3.0\right)$$
   * Computes exact posterior Standard Error:
     $$SE(\theta) = \frac{1}{\sqrt{I_{\text{prior}} + \sum_{i} P_i(1 - P_i)}}$$
   * Stops between **10 and 25 steps** as soon as $SE(\theta) \le 0.43$.
2. **LLTM Vocabulary Seeding (`seed_user_vocabulary`)**:
   * Shifts every lexicon word's effective difficulty $b'$ using the learner's native language cognate score and max selected domain score:
     $$b' = b_{\text{base}} - 0.65 \cdot \text{cognate} - 0.35 \cdot \text{domain}$$
   * Bulk-inserts all words with $P(\text{known} \mid \theta, b') \ge 0.70$ (plus explicit test clicks) into `UserWord`.

---

## REST API Endpoints

| Method | Endpoint | Auth | Description |
| :--- | :--- | :--- | :--- |
| `POST` | `/api/register/` | Public | Register user (`email`, `password`, `native_language`) |
| `POST` | `/api/login/` | Public | Obtain SimpleJWT `access` and `refresh` tokens |
| `POST` | `/api/token/refresh/` | Public | Refresh an expired `access` token |
| `POST` | `/api/logout/` | Bearer JWT | Blacklist a `refresh` token |
| `GET / PATCH` | `/api/profile/` | Bearer JWT | Retrieve or update `native_language` and `selected_domains` |
| `POST` | `/api/irt/start/` | Bearer JWT | Save selected domains, initialize Redis CAT state, return word 1 |
| `POST` | `/api/irt/answer/` | Bearer JWT | Submit `{"word_id": int, "known": 0\|1}`; returns next word or final $\theta$ & seeded count |

---

## Setup & Commands

### 1. Database Migrations & Lexicon Import
```bash
python back_end/manage.py migrate
python back_end/manage.py load_lexicon --replace
```

### 2. Run the Development Server
```bash
python back_end/manage.py runserver
```
Open **`http://127.0.0.1:8000/`** in your browser.

### 3. Run Tests & Quality Checks
```bash
python back_end/manage.py test core -v 2
pre-commit run --all-files -v
```

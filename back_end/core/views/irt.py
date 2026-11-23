import json
import os
import random
from typing import Any, cast

import numpy as np
import redis
from django.db import transaction
from django.db.models import F
from django.db.models.functions import Abs
from rest_framework import status
from rest_framework.decorators import api_view, permission_classes
from rest_framework.permissions import IsAuthenticated
from rest_framework.request import Request
from rest_framework.response import Response

from core.models import LexiconWord, User, UserWord

# Connect to local Redis
r = redis.Redis(
    host=os.getenv("REDIS_HOST", "localhost"),
    port=int(os.getenv("REDIS_PORT", "6379")),
    db=0,
    decode_responses=True,
)

MIN_STEPS = 10
MAX_STEPS = 25
TARGET_SE = 0.43
PRIOR_PRECISION = 1.0

W_COG = 0.65  # Cognate difficulty reduction weight
W_DOM = 0.35  # Reduced domain weight (keeps low-level noise negligible)
KNOWN_THRESHOLD = 0.70

VALID_LANGS = {
    "pl",
    "es",
    "fr",
    "de",
    "it",
    "pt",
    "nl",
    "sv",
    "uk",
    "ru",
    "cs",
    "tr",
}
VALID_DOMAINS = {
    "dom_it_cs",
    "dom_finance_econ",
    "dom_business_mgmt",
    "dom_medicine_health",
    "dom_biology_nature",
    "dom_physics_engineering",
    "dom_chemistry",
    "dom_mathematics",
    "dom_law_politics",
    "dom_history_war",
    "dom_psychology_soc",
    "dom_philosophy_rel",
    "dom_literature_arts",
    "dom_music_film",
    "dom_scifi_fantasy",
    "dom_travel_geog",
    "dom_food_culinary",
    "dom_sports_fitness",
    "dom_environment",
    "dom_education_ling",
}


def get_next_calibration_word(
    theta: float = 0.0,
    native_lang: str | None = None,
    selected_domains: list[str] | None = None,
    asked_ids: set[int] | list[int] | None = None,
) -> LexiconWord | None:
    """
    Finds a word with P(Known) ≈ 0.50 (b_base ≈ theta) that has no cognate
    overlap with the user's native language and no overlap with their domains.
    """
    filters: dict[str, Any] = {}

    if native_lang in VALID_LANGS:
        filters[f"cog_{native_lang}"] = 0.0

    for dom in selected_domains or []:
        if dom in VALID_DOMAINS:
            filters[f"{dom}__lte"] = 0.10

    queryset = LexiconWord.objects.filter(**filters)

    if asked_ids:
        queryset = queryset.exclude(id__in=asked_ids)

    candidates = list(
        queryset.annotate(diff=Abs(F("b_base") - theta)).order_by("diff")[:5]
    )

    if not candidates:
        candidates = list(
            LexiconWord.objects.exclude(id__in=(asked_ids or []))
            .annotate(diff=Abs(F("b_base") - theta))
            .order_by("diff")[:5]
        )

    if not candidates:
        return None

    return random.choice(candidates)  # nosec B311


def calculate_standard_error(theta: float, asked_b: list[float]) -> float:
    """
    Recomputes exact posterior Standard Error at the current theta estimate
    across all items answered so far.
    """
    if not asked_b:
        return float(1.0 / np.sqrt(PRIOR_PRECISION))

    b_arr = np.array(asked_b, dtype=float)
    probs = 1.0 / (1.0 + np.exp(-(theta - b_arr)))
    test_info = PRIOR_PRECISION + float(np.sum(probs * (1.0 - probs)))
    return float(1.0 / np.sqrt(test_info))


def should_stop_test(step: int, se: float) -> bool:
    """Standard 3-part CAT stopping rule: min floor, SE target, max ceiling."""
    if step >= MAX_STEPS:
        return True
    if step >= MIN_STEPS and se <= TARGET_SE:
        return True
    return False


def seed_user_vocabulary(
    user: User,
    theta: float,
    explicit_known_ids: set[int] | None = None,
    explicit_unknown_ids: set[int] | None = None,
) -> int:
    """
    Applies the LLTM shift across all 7,900 LexiconWords and bulk-inserts
    predicted known words into UserWord. Runs in ~150-250ms.
    """
    explicit_known_ids = explicit_known_ids or set()
    explicit_unknown_ids = explicit_unknown_ids or set()

    # 1. Pick only the columns needed for this specific user
    cog_col = (
        f"cog_{user.native_language}" if user.native_language in VALID_LANGS else None
    )
    dom_cols = [d for d in (user.selected_domains or []) if d in VALID_DOMAINS]

    query_fields = ["id", "word", "pos_clean", "b_base"]
    if cog_col:
        query_fields.append(cog_col)
    query_fields.extend(dom_cols)

    rows = list(LexiconWord.objects.values_list(*query_fields))
    if not rows:
        return 0

    # 2. Vectorized LLTM calculation in NumPy
    b_base = np.array([row[3] for row in rows], dtype=float)

    col_idx = 4
    if cog_col:
        cog_scores = np.array([row[col_idx] for row in rows], dtype=float)
        col_idx += 1
    else:
        cog_scores = np.zeros(len(rows), dtype=float)

    if dom_cols:
        dom_matrix = np.array([row[col_idx:] for row in rows], dtype=float)
        dom_scores = dom_matrix.max(axis=1)
    else:
        dom_scores = np.zeros(len(rows), dtype=float)

    b_prime = b_base - (W_COG * cog_scores) - (W_DOM * dom_scores)
    probs = 1.0 / (1.0 + np.exp(-(theta - b_prime)))

    # 3. Build bulk insert list, overriding predictions with explicit test clicks
    to_create: list[UserWord] = []
    for i, row in enumerate(rows):
        word_id = int(row[0])
        word_text = str(row[1])
        pos_clean = str(row[2])

        if word_id in explicit_unknown_ids:
            continue  # User explicitly said they don't know this word

        if word_id in explicit_known_ids or float(probs[i]) >= KNOWN_THRESHOLD:
            to_create.append(
                UserWord(
                    user=user,
                    word=word_text,
                    pos_clean=pos_clean,
                )
            )

    # 4. Single batched DB write (~100ms for 4,000 rows in Postgres)
    with transaction.atomic():
        if explicit_unknown_ids:
            unknown_words = LexiconWord.objects.filter(
                id__in=explicit_unknown_ids
            ).values_list("word", flat=True)
            UserWord.objects.filter(user=user, word__in=unknown_words).delete()

        UserWord.objects.bulk_create(
            to_create,
            batch_size=1000,
            ignore_conflicts=True,
        )

    return len(to_create)


@api_view(["POST"])
@permission_classes([IsAuthenticated])
def start_vocab_test(request: Request) -> Response:
    """
    Initializes the session in Redis and returns the first word.
    Optional payload: {"domains": ["dom_it_cs"]}
    """
    user = cast(User, request.user)
    data = request.data

    # Only overwrite user's selected_domains if explicitly passed in the request body
    if isinstance(data, dict) and "domains" in data:
        raw_domains = data.get("domains")
        if isinstance(raw_domains, list):
            user.selected_domains = [d for d in raw_domains if d in VALID_DOMAINS]
            user.save(update_fields=["selected_domains"])

    first_word = get_next_calibration_word(
        theta=0.0,
        native_lang=user.native_language,
        selected_domains=user.selected_domains,
    )
    if first_word is None:
        return Response(
            {"error": "No calibration words available in lexicon."},
            status=status.HTTP_503_SERVICE_UNAVAILABLE,
        )

    session_key = f"vocab_test:{user.id}"
    state = {
        "theta": 0.0,
        "step": 1,
        "asked_ids": [],
        "asked_b": [],
        "known_ids": [],
        "unknown_ids": [],
    }

    # Expire the Redis key after 1 hour
    r.setex(session_key, 3600, json.dumps(state))

    return Response(
        {
            "step": 1,
            "word": {
                "id": first_word.id,
                "text": first_word.word,
                "pos": first_word.pos_clean,
            },
        }
    )


@api_view(["POST"])
@permission_classes([IsAuthenticated])
def answer_word(request: Request) -> Response:
    """
    Processes the click, updates Theta, and returns the next word.
    When the stopping criterion is reached, saves final Theta and seeds UserWord.
    Payload: {"word_id": 145, "known": 1}
    """
    user = cast(User, request.user)
    session_key = f"vocab_test:{user.id}"

    state_str = r.get(session_key)
    if not isinstance(state_str, str) or not state_str:
        return Response(
            {"error": "Session expired or not started."},
            status=status.HTTP_400_BAD_REQUEST,
        )

    try:
        word_id = int(request.data["word_id"])
        known = int(bool(int(request.data["known"])))
    except (KeyError, TypeError, ValueError):
        return Response(
            {"error": "Valid 'word_id' and 'known' (0 or 1) are required."},
            status=status.HTTP_400_BAD_REQUEST,
        )

    state = json.loads(state_str)
    theta = float(state["theta"])
    step = int(state["step"])
    asked_ids: set[int] = set(state["asked_ids"])
    asked_b: list[float] = list(state["asked_b"])
    known_ids: set[int] = set(state.get("known_ids", []))
    unknown_ids: set[int] = set(state.get("unknown_ids", []))

    if word_id in asked_ids:
        return Response(
            {"error": "This word has already been answered in this session."},
            status=status.HTTP_400_BAD_REQUEST,
        )

    try:
        word = LexiconWord.objects.get(id=word_id)
    except LexiconWord.DoesNotExist:
        return Response(
            {"error": "Word not found in lexicon."},
            status=status.HTTP_404_NOT_FOUND,
        )

    b = float(word.b_base)

    # 1PL IRT P(Known)
    p = 1.0 / (1.0 + np.exp(-(theta - b)))

    lr = 1.2 / (1.0 + 0.15 * step)
    new_theta = float(np.clip(theta + lr * (known - p), -3.0, 3.0))

    asked_ids.add(word_id)
    asked_b.append(b)
    if known == 1:
        known_ids.add(word_id)
    else:
        unknown_ids.add(word_id)
    step += 1

    current_se = calculate_standard_error(new_theta, asked_b)
    completed_steps = len(asked_ids)

    if should_stop_test(completed_steps, current_se):
        user.vocab_theta = new_theta
        user.save(update_fields=["vocab_theta"])

        seeded_count = seed_user_vocabulary(
            user=user,
            theta=new_theta,
            explicit_known_ids=known_ids,
            explicit_unknown_ids=unknown_ids,
        )

        r.delete(session_key)

        return Response(
            {
                "is_complete": True,
                "final_theta": round(new_theta, 3),
                "standard_error": round(current_se, 3),
                "steps_taken": completed_steps,
                "seeded_words": seeded_count,
            }
        )

    next_word = get_next_calibration_word(
        theta=new_theta,
        native_lang=user.native_language,
        selected_domains=user.selected_domains,
        asked_ids=asked_ids,
    )
    if next_word is None:
        return Response(
            {"error": "No more calibration words available."},
            status=status.HTTP_400_BAD_REQUEST,
        )

    state["theta"] = new_theta
    state["step"] = step
    state["asked_ids"] = list(asked_ids)
    state["asked_b"] = asked_b
    state["known_ids"] = list(known_ids)
    state["unknown_ids"] = list(unknown_ids)
    r.setex(session_key, 3600, json.dumps(state))

    return Response(
        {
            "is_complete": False,
            "step": step,
            "theta": round(new_theta, 3),
            "standard_error": round(current_se, 3),
            "word": {
                "id": next_word.id,
                "text": next_word.word,
                "pos": next_word.pos_clean,
            },
        }
    )

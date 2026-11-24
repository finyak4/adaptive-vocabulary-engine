"""
Computerized Adaptive Testing (CAT) views and vocabulary seeding logic
using 1PL Item Response Theory (IRT) and Linear Logistic Test Model (LLTM).
"""

import json
import logging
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

logger = logging.getLogger(__name__)

# Connect to local Redis for ephemeral CAT session state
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
W_DOM = 0.35  # Domain difficulty reduction weight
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
    Select a calibration word with P(Known) ≈ 0.50 (b_base ≈ theta) that has
    no cognate overlap with the user's native language and minimal overlap with
    their selected domains (Maximum Fisher Information item selection).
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
        logger.debug(
            "No strict calibration candidates at theta=%.3f; using fallback",
            theta,
        )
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
    Recompute exact posterior Standard Error at the current theta estimate
    across all items answered so far: SE(theta) = 1 / sqrt(I_prior + sum(P_i * Q_i)).
    """
    if not asked_b:
        return float(1.0 / np.sqrt(PRIOR_PRECISION))

    b_arr = np.array(asked_b, dtype=float)
    probs = 1.0 / (1.0 + np.exp(-(theta - b_arr)))
    test_info = PRIOR_PRECISION + float(np.sum(probs * (1.0 - probs)))
    return float(1.0 / np.sqrt(test_info))


def should_stop_test(step: int, se: float) -> bool:
    """
    Evaluate the 3-part CAT stopping criterion:
    - Minimum floor of MIN_STEPS items
    - Target precision threshold (SE <= TARGET_SE)
    - Maximum ceiling of MAX_STEPS items
    """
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
    Apply the LLTM difficulty shift (b' = b_base - W_COG*cog - W_DOM*dom)
    across all LexiconWords and bulk-insert predicted known words (P >= 0.70)
    and explicitly known test words into UserWord.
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
        logger.warning("seed_user_vocabulary called when LexiconWord table is empty")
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

    # 4. Single batched DB write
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

    logger.info(
        "Seeded %d UserWord entries for user id=%s at theta=%.3f",
        len(to_create),
        user.id,
        theta,
    )
    return len(to_create)


@api_view(["POST"])
@permission_classes([IsAuthenticated])
def start_vocab_test(request: Request) -> Response:
    """
    Initialize an adaptive vocabulary test session in Redis and return the first word.
    Optional JSON payload: `{"domains": ["dom_it_cs", ...]}`.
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
        logger.error(
            "Cannot start IRT test for user id=%s: LexiconWord is empty", user.id
        )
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
    logger.info(
        "Started IRT session for user id=%s (lang=%s, domains=%s, first_word=%s)",
        user.id,
        user.native_language,
        user.selected_domains,
        first_word.word,
    )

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
    Process a user's binary response (`{"word_id": int, "known": 0 | 1}`),
    update the ability estimate (theta) and Standard Error, and either return
    the next calibration word or finalize the test and seed UserWord.
    """
    user = cast(User, request.user)
    session_key = f"vocab_test:{user.id}"

    state_str = r.get(session_key)
    if not isinstance(state_str, str) or not state_str:
        logger.warning(
            "IRT answer submitted with expired/missing session for user id=%s", user.id
        )
        return Response(
            {"error": "Session expired or not started."},
            status=status.HTTP_400_BAD_REQUEST,
        )

    try:
        word_id = int(request.data["word_id"])
        known = int(bool(int(request.data["known"])))
    except (KeyError, TypeError, ValueError):
        logger.warning(
            "Invalid IRT answer payload from user id=%s: %s", user.id, request.data
        )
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
        logger.warning(
            "Duplicate answer for word_id=%d in active session for user id=%s",
            word_id,
            user.id,
        )
        return Response(
            {"error": "This word has already been answered in this session."},
            status=status.HTTP_400_BAD_REQUEST,
        )

    try:
        word = LexiconWord.objects.get(id=word_id)
    except LexiconWord.DoesNotExist:
        logger.warning("LexiconWord id=%d not found for user id=%s", word_id, user.id)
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
        logger.info(
            "Completed IRT test for user id=%s in %d steps "
            "(theta=%.3f, se=%.3f, seeded=%d)",
            user.id,
            completed_steps,
            new_theta,
            current_se,
            seeded_count,
        )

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
        logger.warning("Ran out of calibration words for user id=%s", user.id)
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

    logger.debug(
        "IRT step %d for user id=%s: theta=%.3f, se=%.3f, next_word=%s",
        step,
        user.id,
        new_theta,
        current_se,
        next_word.word,
    )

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

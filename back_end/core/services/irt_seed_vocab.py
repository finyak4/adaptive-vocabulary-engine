import logging
import random
from typing import Any

import numpy as np
from django.db import transaction
from django.db.models import F
from django.db.models.functions import Abs

from core.constants import Domain, Language
from core.models import LexiconWord, User, UserWord
from core.services.irt_math import predict_known_probabilities

logger = logging.getLogger(__name__)

KNOWN_THRESHOLD = 0.70

MAX_DOMAIN_OVERLAP = 0.10
CANDIDATE_POOL_SIZE = 5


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
        f"cog_{user.native_language}"
        if user.native_language in Language.values
        else None
    )
    dom_cols = [f"dom_{d}" for d in (user.selected_domains or []) if d in Domain.values]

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
    cog_scores: np.ndarray[Any, Any] | None = None
    if cog_col:
        cog_scores = np.array([row[col_idx] for row in rows], dtype=float)
        col_idx += 1

    dom_matrix: np.ndarray[Any, Any] | None = (
        np.array([row[col_idx:] for row in rows], dtype=float) if dom_cols else None
    )

    probs = predict_known_probabilities(theta, b_base, cog_scores, dom_matrix)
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

    if native_lang in Language.values:
        filters[f"cog_{native_lang}"] = 0.0

    for dom in selected_domains or []:
        if dom in Domain.values:
            filters[f"dom_{dom}__lte"] = MAX_DOMAIN_OVERLAP

    queryset = LexiconWord.objects.filter(**filters)

    if asked_ids:
        queryset = queryset.exclude(id__in=asked_ids)

    candidates = list(
        queryset.annotate(diff=Abs(F("b_base") - theta)).order_by("diff")[
            :CANDIDATE_POOL_SIZE
        ]
    )

    if not candidates:
        logger.debug(
            "No strict calibration candidates at theta=%.3f; using fallback",
            theta,
        )
        candidates = list(
            LexiconWord.objects.exclude(id__in=(asked_ids or []))
            .annotate(diff=Abs(F("b_base") - theta))
            .order_by("diff")[:CANDIDATE_POOL_SIZE]
        )

    if not candidates:
        return None

    return random.choice(candidates)  # nosec B311

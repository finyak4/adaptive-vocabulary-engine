import logging

import numpy as np
from django.db import transaction

from core.constants import Domain, Language
from core.models import LexiconWord, User, UserWord
from core.services.irt_math import predict_known_probabilities

logger = logging.getLogger(__name__)

W_COG = 0.65  # Cognate difficulty reduction weight
W_DOM = 0.35
KNOWN_THRESHOLD = 0.70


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

    probs = predict_known_probabilities(theta, b_base, cog_scores, dom_scores)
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

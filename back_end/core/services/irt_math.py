import logging
import random
from typing import Any

import numpy as np
from django.db.models import F
from django.db.models.functions import Abs

from core.constants import Domain, Language
from core.models import LexiconWord

logger = logging.getLogger(__name__)

MAX_DOMAIN_OVERLAP = 0.10
CANDIDATE_POOL_SIZE = 5

MIN_STEPS = 10
MAX_STEPS = 25
TARGET_SE = 0.43
PRIOR_PRECISION = 1.0
W_COG = 0.65  # Cognate difficulty reduction weight
W_DOM = 0.35  # Domain difficulty reduction weight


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
            .order_by("diff")[:5]
        )

    if not candidates:
        return None

    return random.choice(candidates)  # nosec B311


def p_known(theta: float, difficulty: float) -> float:
    """1PL IRT probability that a learner with ability theta knows a word."""
    return 1.0 / (1.0 + np.exp(-(theta - difficulty)))


def calculate_standard_error(theta: float, asked_b: list[float]) -> float:
    """
    Recompute exact posterior Standard Error at the current theta estimate
    across all items answered so far: SE(theta) = 1 / sqrt(I_prior + sum(P_i * Q_i)).
    """
    if not asked_b:
        return float(1.0 / np.sqrt(PRIOR_PRECISION))

    b_arr = np.array(asked_b, dtype=float)
    probs = p_known(theta, b_arr)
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


def predict_known_probabilities(
    theta: float,
    b_base: np.ndarray,
    cog_scores: np.ndarray | None = None,
    dom_matrix: np.ndarray | None = None,
) -> np.ndarray:
    """Apply LLTM difficulty shift and return P(Known) for each word."""
    b_prime = b_base.astype(float)
    if cog_scores is not None:
        b_prime = b_prime - (W_COG * cog_scores)
    if dom_matrix is not None:
        b_prime = b_prime - (W_DOM * dom_matrix.max(axis=1))
    return p_known(theta, b_prime)

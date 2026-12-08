from typing import Any, overload

import numpy as np

MIN_STEPS = 10
MAX_STEPS = 25
TARGET_SE = 0.43
PRIOR_PRECISION = 1.0

W_COG = 0.65  # Cognate difficulty reduction weight
W_DOM = 0.35  # Domain difficulty reduction weight

INITIAL_LR = 1.2
LR_DECAY = 0.15
THETA_MIN = -3.0
THETA_MAX = 3.0


@overload
def p_known(theta: float, difficulty: float) -> float: ...


@overload
def p_known(theta: float, difficulty: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]: ...


def p_known(
    theta: float, difficulty: float | np.ndarray[Any, Any]
) -> float | np.ndarray[Any, Any]:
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


def update_theta(theta: float, difficulty: float, known: bool, step: int) -> float:
    p = float(p_known(theta, difficulty))
    lr = INITIAL_LR / (1.0 + LR_DECAY * step)
    return float(np.clip(theta + lr * (int(known) - p), THETA_MIN, THETA_MAX))

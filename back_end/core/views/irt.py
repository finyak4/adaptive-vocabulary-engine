"""
Computerized Adaptive Testing (CAT) views and vocabulary seeding logic
using 1PL Item Response Theory (IRT) and Linear Logistic Test Model (LLTM).
"""

import logging
from typing import cast

from django.shortcuts import get_object_or_404
from rest_framework import status
from rest_framework.decorators import api_view, permission_classes
from rest_framework.permissions import IsAuthenticated
from rest_framework.request import Request
from rest_framework.response import Response

from core.models import LexiconWord, User
from core.serializers import (
    AnswerWordSerializer,
    CalibrationWordSerializer,
    StartVocabTestSerializer,
)
from core.services.irt_math import (
    calculate_standard_error,
    should_stop_test,
    update_theta,
)
from core.services.irt_seed_vocab import get_next_calibration_word, seed_user_vocabulary
from core.services.irt_session import (
    CatSession,
    delete_session,
    load_session,
    save_session,
)

logger = logging.getLogger(__name__)


@api_view(["POST"])
@permission_classes([IsAuthenticated])
def start_vocab_test(request: Request) -> Response:
    """
    Initialize an adaptive vocabulary test session in Redis and return the first word.
    Optional JSON payload: `{"domains": ["it_cs", ...]}`.
    """
    user = cast(User, request.user)
    serializer = StartVocabTestSerializer(data=request.data)
    serializer.is_valid(raise_exception=True)

    # Only overwrite user's selected_domains if explicitly passed in the request body
    if "domains" in serializer.validated_data:
        user.selected_domains = serializer.validated_data["domains"]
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

    session = CatSession()
    save_session(user.id, session)
    logger.info(
        "Started IRT session for user id=%s (lang=%s, domains=%s, first_word=%s)",
        user.id,
        user.native_language,
        user.selected_domains,
        first_word.word,
    )

    return Response(
        {
            "step": session.step,
            "word": CalibrationWordSerializer(first_word).data,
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
    session = load_session(user.id)

    if session is None:
        logger.warning(
            "IRT answer submitted with expired/missing session for user id=%s", user.id
        )
        return Response(
            {"error": "Session expired or not started."},
            status=status.HTTP_400_BAD_REQUEST,
        )

    serializer = AnswerWordSerializer(data=request.data)
    serializer.is_valid(raise_exception=True)
    word_id = serializer.validated_data["word_id"]
    known = serializer.validated_data["known"]

    if word_id in session.asked_ids:
        logger.warning(
            "Duplicate answer for word_id=%d in active session for user id=%s",
            word_id,
            user.id,
        )
        return Response(
            {"error": "This word has already been answered in this session."},
            status=status.HTTP_400_BAD_REQUEST,
        )

    word = get_object_or_404(LexiconWord, id=word_id)

    # 1PL IRT P(Known)
    new_theta = update_theta(session.theta, float(word.b_base), known, session.step)
    session.record_answer(word_id, float(word.b_base), known, new_theta)
    current_se = calculate_standard_error(session.theta, session.asked_b)

    if should_stop_test(session.completed_steps, current_se):
        user.vocab_theta = session.theta
        user.save(update_fields=["vocab_theta"])
        seeded_count = seed_user_vocabulary(
            user=user,
            theta=session.theta,
            explicit_known_ids=set(session.known_ids),
            explicit_unknown_ids=set(session.unknown_ids),
        )
        delete_session(user.id)
        logger.info(
            "Completed IRT test for user id=%s in %d steps "
            "(theta=%.3f, se=%.3f, seeded=%d)",
            user.id,
            session.completed_steps,
            session.theta,
            current_se,
            seeded_count,
        )
        return Response(
            {
                "is_complete": True,
                "final_theta": round(session.theta, 3),
                "standard_error": round(current_se, 3),
                "steps_taken": session.completed_steps,
                "seeded_words": seeded_count,
            }
        )

    next_word = get_next_calibration_word(
        theta=session.theta,
        native_lang=user.native_language,
        selected_domains=user.selected_domains,
        asked_ids=session.asked_ids,
    )

    if next_word is None:
        logger.warning("Ran out of calibration words for user id=%s", user.id)
        return Response(
            {"error": "No more calibration words available."},
            status=status.HTTP_400_BAD_REQUEST,
        )

    save_session(user.id, session)
    logger.debug(
        "IRT step %d for user id=%s: theta=%.3f, se=%.3f, next_word=%s",
        session.step,
        user.id,
        session.theta,
        current_se,
        next_word.word,
    )
    return Response(
        {
            "is_complete": False,
            "step": session.step,
            "theta": round(session.theta, 3),
            "standard_error": round(current_se, 3),
            "word": CalibrationWordSerializer(next_word).data,
        }
    )

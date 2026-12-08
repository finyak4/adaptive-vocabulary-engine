import json
import logging
import os
from dataclasses import dataclass, field
from functools import lru_cache

import redis

logger = logging.getLogger(__name__)

SESSION_TTL_SECONDS = 3600


@lru_cache(maxsize=1)
def get_redis_client() -> redis.Redis:
    return redis.Redis(
        host=os.getenv("REDIS_HOST", "localhost"),
        port=int(os.getenv("REDIS_PORT", "6379")),
        db=0,
        decode_responses=True,
    )


def _session_key(user_id: int) -> str:
    return f"vocab_test:{user_id}"


@dataclass
class CatSession:
    theta: float = 0.0
    asked_b: list[float] = field(default_factory=list)
    known_ids: list[int] = field(default_factory=list)
    unknown_ids: list[int] = field(default_factory=list)

    @property
    def asked_ids(self) -> set[int]:
        return set(self.known_ids) | set(self.unknown_ids)

    @property
    def completed_steps(self) -> int:
        return len(self.asked_ids)

    @property
    def step(self) -> int:
        return self.completed_steps + 1

    def record_answer(
        self, word_id: int, difficulty: float, known: bool, new_theta: float
    ) -> None:
        self.theta = new_theta
        self.asked_b.append(difficulty)
        if known:
            self.known_ids.append(word_id)
        else:
            self.unknown_ids.append(word_id)

    def to_json(self) -> str:
        return json.dumps(
            {
                "theta": self.theta,
                "asked_b": self.asked_b,
                "known_ids": self.known_ids,
                "unknown_ids": self.unknown_ids,
            }
        )

    @classmethod
    def from_json(cls, raw: str) -> "CatSession":
        return cls(**json.loads(raw))


def load_session(user_id: int) -> CatSession | None:
    """Load an active CAT session from Redis for `user_id`, or None if absent."""
    raw = get_redis_client().get(_session_key(user_id))
    if not isinstance(raw, str) or not raw:
        logger.debug("No active IRT session in Redis for user id=%s", user_id)
        return None
    return CatSession.from_json(raw)


def save_session(user_id: int, session: CatSession) -> None:
    """Persist `session` to Redis with a sliding TTL."""
    get_redis_client().setex(
        _session_key(user_id), SESSION_TTL_SECONDS, session.to_json()
    )
    logger.debug(
        "Saved IRT session for user id=%s (step=%d, theta=%.3f)",
        user_id,
        session.step,
        session.theta,
    )


def delete_session(user_id: int) -> None:
    """Delete the temporary CAT session from Redis once completed."""
    get_redis_client().delete(_session_key(user_id))
    logger.debug("Deleted IRT session for user id=%s", user_id)

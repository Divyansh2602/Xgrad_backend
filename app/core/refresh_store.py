"""
Redis-backed store for opaque refresh tokens.

The access token (JWT) stays stateless and short-lived; the refresh token is an
opaque random string whose only authority is its presence in Redis. This buys two
things a bare JWT cannot:

  * REVOCATION — deleting the Redis key (logout) immediately kills the session.
  * ROTATION   — every refresh consumes the old token (atomic GETDEL) and issues a
                 new one, so a stolen refresh token is single-use.

Failure policy:
  * issue  → fail soft. If Redis is unreachable, return None; login still succeeds
             with just an access token (degraded, not broken — matters in tests /
             brief Redis blips).
  * rotate → fail closed. Any miss/error returns None, which the caller turns into
             401. A refresh token that cannot be verified is not honored.
"""
import logging
import secrets
from typing import Optional

import redis.asyncio as aioredis

from app.core.config import settings

logger = logging.getLogger(__name__)

_PREFIX = "refresh:"
_client: Optional[aioredis.Redis] = None


def _get_client() -> aioredis.Redis:
    global _client
    if _client is None:
        _client = aioredis.from_url(settings.REDIS_URL, decode_responses=True)
    return _client


async def issue_refresh_token(user_id: str, role: str) -> Optional[str]:
    """Mint a new refresh token and persist it with a TTL. Returns None on Redis error."""
    token = secrets.token_urlsafe(48)
    ttl_seconds = settings.REFRESH_TOKEN_EXPIRE_DAYS * 24 * 3600
    try:
        await _get_client().set(f"{_PREFIX}{token}", f"{user_id}:{role}", ex=ttl_seconds)
        return token
    except Exception as e:  # noqa: BLE001 — degrade gracefully, never 500 on login
        logger.warning({"event": "refresh_issue_failed", "error": str(e)})
        return None


async def rotate_refresh_token(token: str) -> Optional[tuple[str, str]]:
    """
    Atomically consume `token` (GETDEL) and return (user_id, role) if it was valid.
    Returns None if missing, expired, or Redis is unreachable — caller -> 401.
    """
    try:
        raw = await _get_client().getdel(f"{_PREFIX}{token}")
    except Exception as e:  # noqa: BLE001 — fail closed
        logger.warning({"event": "refresh_rotate_failed", "error": str(e)})
        return None
    if not raw:
        return None
    user_id, _, role = raw.partition(":")
    return user_id, role


async def revoke_refresh_token(token: str) -> None:
    """Delete a refresh token (logout). Silent no-op if absent or Redis is down."""
    try:
        await _get_client().delete(f"{_PREFIX}{token}")
    except Exception as e:  # noqa: BLE001
        logger.warning({"event": "refresh_revoke_failed", "error": str(e)})

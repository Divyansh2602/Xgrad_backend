"""
Single, shared rate limiter used by every router.

SECURITY [HIGH]: previously each module created its own ``Limiter()`` with default
in-memory storage. That meant (a) limits were not shared across uvicorn workers /
replicas — an attacker got ``limit × num_workers`` attempts — and (b) state was
duplicated. This module exposes ONE limiter backed by Redis so brute-force limits
hold globally.
"""
from slowapi import Limiter
from slowapi.util import get_remote_address

from app.core.config import settings

limiter = Limiter(
    key_func=get_remote_address,
    storage_uri=settings.rate_limit_storage,
    enabled=settings.RATE_LIMIT_ENABLED,
    # Fail open if Redis is briefly unreachable rather than rejecting all traffic.
    swallow_errors=True,
)

"""
Shared test configuration.

Rate limiting is disabled for the whole test session. The limiter keys on client
IP, and the in-test client always presents the same address, so the many
register/login calls across the suite would otherwise share one bucket and trip
the per-IP limit (a latent flakiness source in the original suite).
"""
import os

os.environ["RATE_LIMIT_ENABLED"] = "false"

from app.core.limiter import limiter

limiter.enabled = False

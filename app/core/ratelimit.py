"""In-process token-bucket rate limiting.

Per instance by design: it blunts brute force and runaway clients cheaply. Correctness never
depends on it (events are de-duplicated and jobs are claimed in the database), so a shared store
isn't required. With many instances the effective limit is N x the configured rate (see the README).
"""

import math
import time
from dataclasses import dataclass

from fastapi import Request

from app.core.errors import AppError

MAX_BUCKETS = 50_000


@dataclass
class _Bucket:
    tokens: float
    updated: float


class RateLimiter:
    def __init__(self, *, enabled: bool = True) -> None:
        self.enabled = enabled
        self._buckets: dict[str, _Bucket] = {}

    def hit(self, key: str, *, capacity: int, per_seconds: float) -> None:
        """Consume one token or raise 429 with Retry-After."""
        if not self.enabled:
            return
        now = time.monotonic()
        rate = capacity / per_seconds
        bucket = self._buckets.get(key)
        if bucket is None:
            if len(self._buckets) >= MAX_BUCKETS:
                self._buckets.clear()  # crude memory bound; fine for a per-instance limiter
            bucket = _Bucket(tokens=capacity, updated=now)
            self._buckets[key] = bucket
        bucket.tokens = min(capacity, bucket.tokens + (now - bucket.updated) * rate)
        bucket.updated = now
        if bucket.tokens < 1:
            retry_after = math.ceil((1 - bucket.tokens) / rate)
            raise AppError(
                "RATE_LIMITED",
                "Too many requests, slow down a little",
                429,
                {"retryAfter": retry_after},
            )
        bucket.tokens -= 1


def client_ip(request: Request) -> str:
    # Uvicorn's --proxy-headers already resolved X-Forwarded-For into request.client.
    return request.client.host if request.client else "unknown"


def get_limiter(request: Request) -> RateLimiter:
    limiter: RateLimiter = request.app.state.limiter
    return limiter

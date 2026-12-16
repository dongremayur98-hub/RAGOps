"""Rate limits (M5.4): a token bucket per key, kept in this process's memory.

Each key (for example "chat:user:<tenant>:<user>") has a bucket that holds up to per_minute
tokens and refills at per_minute tokens a minute. A request takes one token; with none left
it is refused with RateLimitedError, which says how many seconds until one is back. Bursts
up to per_minute are allowed, then the steady rate.

A bucket that has refilled completely is the same as no bucket, so once there are more
than MAX_BUCKETS keys the full ones are forgotten; memory stays bounded by the keys active
in the last minute.

shortcut: memory of one process; with two or more API replicas, move the buckets to
PostgreSQL or Redis (blueprint: Redis only then).
"""

import math
import threading
import time
from collections.abc import Callable

MAX_BUCKETS = 10_000


class RateLimitedError(Exception):
    """Too many requests of one kind; retry_after says when to try again. Shown to users."""

    def __init__(self, retry_after: int):
        super().__init__(f"Too many requests; try again in {retry_after} seconds.")
        self.retry_after = retry_after


class RateLimiter:
    """Token buckets by key. clock is injectable so tests control time."""

    def __init__(self, clock: Callable[[], float] = time.monotonic):
        self._clock = clock
        # key -> (tokens, last update, per_minute)
        self._buckets: dict[str, tuple[float, float, int]] = {}
        self._lock = threading.Lock()  # sync routes run in a thread pool

    # Takes one token from the key's bucket, or raises RateLimitedError.
    def check(self, key: str, per_minute: int) -> None:
        now = self._clock()
        with self._lock:
            if key not in self._buckets and len(self._buckets) >= MAX_BUCKETS:
                self._forget_full_buckets(now)
            tokens, updated, _ = self._buckets.get(key, (float(per_minute), now, per_minute))
            tokens = _refilled(tokens, now - updated, per_minute)
            if tokens < 1:
                self._buckets[key] = (tokens, now, per_minute)
                raise RateLimitedError(math.ceil((1 - tokens) * 60 / per_minute))
            self._buckets[key] = (tokens - 1, now, per_minute)

    # Drops the buckets that have refilled completely; called with the lock held.
    def _forget_full_buckets(self, now: float) -> None:
        for key, (tokens, updated, per_minute) in list(self._buckets.items()):
            if _refilled(tokens, now - updated, per_minute) >= per_minute:
                del self._buckets[key]


# The tokens a bucket holds after waiting this many seconds, never more than it can hold.
def _refilled(tokens: float, seconds: float, per_minute: int) -> float:
    return min(float(per_minute), tokens + seconds * per_minute / 60)

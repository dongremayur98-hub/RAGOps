"""Tests for the token-bucket rate limiter (M5.4), on a clock the test moves by hand."""

import pytest

from ragops import rate_limit
from ragops.rate_limit import RateLimitedError, RateLimiter


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def test_a_burst_is_allowed_then_the_steady_rate():
    clock = Clock()
    limiter = RateLimiter(clock)
    for _ in range(3):
        limiter.check("chat:alice", 3)

    with pytest.raises(RateLimitedError) as refused:
        limiter.check("chat:alice", 3)
    assert refused.value.retry_after == 20  # one token comes back every 60 / 3 seconds

    clock.now += 20
    limiter.check("chat:alice", 3)
    with pytest.raises(RateLimitedError):
        limiter.check("chat:alice", 3)


def test_keys_are_counted_apart():
    limiter = RateLimiter(Clock())
    limiter.check("chat:alice", 1)

    limiter.check("chat:bob", 1)
    with pytest.raises(RateLimitedError):
        limiter.check("chat:alice", 1)


def test_a_refused_request_spends_nothing():
    clock = Clock()
    limiter = RateLimiter(clock)
    limiter.check("login:a", 1)
    for _ in range(5):
        with pytest.raises(RateLimitedError):
            limiter.check("login:a", 1)

    clock.now += 60
    limiter.check("login:a", 1)


# Full buckets are forgotten once there are many keys, so random keys can't fill memory.
def test_memory_stays_bounded(monkeypatch):
    monkeypatch.setattr(rate_limit, "MAX_BUCKETS", 10)
    clock = Clock()
    limiter = RateLimiter(clock)
    for number in range(10):
        limiter.check(f"login:{number}", 5)
    clock.now += 60  # every bucket has refilled

    limiter.check("login:new", 5)

    assert len(limiter._buckets) == 1

from __future__ import annotations

import asyncio

import pytest

from benchlab.rate_limit import RateLimiter


def test_limiter_spaces_request_starts() -> None:
    now = [0.0]
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        now[0] += seconds

    limiter = RateLimiter(2.0, clock=lambda: now[0], sleep=fake_sleep)

    async def scenario() -> None:
        for _ in range(3):
            await limiter.acquire()

    asyncio.run(scenario())
    assert sleeps == pytest.approx([0.5, 0.5])


def test_first_request_does_not_wait() -> None:
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    limiter = RateLimiter(10.0, clock=lambda: 5.0, sleep=fake_sleep)
    wait = asyncio.run(limiter.acquire())
    assert wait == 0.0
    assert sleeps == []


def test_invalid_rate_is_rejected() -> None:
    with pytest.raises(ValueError):
        RateLimiter(0)

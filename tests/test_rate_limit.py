"""Kayan pencere hız sınırlayıcısı testleri."""

from concurrent.futures import ThreadPoolExecutor

import pytest

from core_engine.security.rate_limit import SlidingWindowLimiter


def test_capacity_and_window_boundary() -> None:
    now = [0.0]
    limiter = SlidingWindowLimiter(
        limit=2,
        window_seconds=10,
        clock=lambda: now[0],
    )

    assert limiter.acquire() is None
    assert limiter.acquire() is None
    assert limiter.acquire() == pytest.approx(10.0)

    now[0] = 9.0
    assert limiter.acquire() == pytest.approx(1.0)

    now[0] = 10.0
    assert limiter.acquire() is None


def test_rejected_requests_do_not_extend_window() -> None:
    now = [0.0]
    limiter = SlidingWindowLimiter(
        limit=1,
        window_seconds=10,
        clock=lambda: now[0],
    )

    assert limiter.acquire() is None

    for second in (2.0, 5.0, 9.0):
        now[0] = second
        assert limiter.acquire() is not None

    now[0] = 10.0
    assert limiter.acquire() is None


def test_concurrent_calls_do_not_exceed_capacity() -> None:
    limiter = SlidingWindowLimiter(
        limit=5,
        window_seconds=60,
        clock=lambda: 0.0,
    )

    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(executor.map(lambda _: limiter.acquire(), range(30)))

    assert sum(result is None for result in results) == 5


@pytest.mark.parametrize("limit", [0, -1])
def test_invalid_limit_is_rejected(limit: int) -> None:
    with pytest.raises(ValueError):
        SlidingWindowLimiter(limit=limit)
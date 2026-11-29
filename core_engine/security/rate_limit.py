"""Tek süreç için thread-safe kayan pencere hız sınırlaması."""

from __future__ import annotations

import math
import time
from collections import deque
from collections.abc import Callable
from threading import Lock


class SlidingWindowLimiter:
    """Belirli zaman penceresinde en fazla limit adet işleme izin ver.

    Başarılı izinler sayılır; reddedilen denemeler pencereye eklenmez.
    Sayaç süreç yeniden başlatıldığında sıfırlanır.
    """

    def __init__(
        self,
        limit: int = 60,
        window_seconds: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise TypeError("limit tam sayı olmalıdır.")

        if limit <= 0:
            raise ValueError("limit sıfırdan büyük olmalıdır.")

        if (
            isinstance(window_seconds, bool)
            or not isinstance(window_seconds, (int, float))
            or not math.isfinite(window_seconds)
            or window_seconds <= 0
        ):
            raise ValueError("Zaman penceresi sonlu ve pozitif olmalıdır.")

        self.limit = limit
        self.window_seconds = float(window_seconds)
        self._clock = clock
        self._timestamps: deque[float] = deque()
        self._lock = Lock()

    def acquire(self) -> float | None:
        """İzin verilirse None, reddedilirse bekleme süresi döndür."""
        with self._lock:
            now = self._clock()
            cutoff = now - self.window_seconds

            while self._timestamps and self._timestamps[0] <= cutoff:
                self._timestamps.popleft()

            if len(self._timestamps) >= self.limit:
                return max(
                    0.0,
                    self._timestamps[0] + self.window_seconds - now,
                )

            self._timestamps.append(now)
            return None
"""Dagilim kaymasi (drift) olcumleri.

PSI (Population Stability Index): referans dagilimin yuzdelik dilimlerine gore
yeni verinin dagilimini karsilastirir. Yaygin yorum: <0.1 stable,
0.1-0.25 warning, >0.25 drift. Bu modul yalnizca hesap yapar.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

STABLE_LIMIT = 0.1
DRIFT_LIMIT = 0.25


def _as_array(values: Sequence[float], name: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    if array.size == 0:
        raise ValueError(f"{name} bos olamaz.")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} sonlu sayilardan olusmali.")
    return array


def psi(
    reference: Sequence[float],
    current: Sequence[float],
    bins: int = 10,
    floor: float = 1e-4,
) -> float:
    """Referansin yuzdelik dilimlerine gore PSI hesapla."""
    edges, shares = reference_bins(reference, bins)
    return psi_from_bins(edges, shares, current, floor)


def reference_bins(
    reference: Sequence[float], bins: int = 10
) -> tuple[list[float], list[float]]:
    """Referansin ic dilim sinirlari ve dilim paylari (dosyaya kaydedilebilir)."""
    if bins < 2:
        raise ValueError("bins en az 2 olmali.")
    ref = _as_array(reference, "reference")
    inner = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)[1:-1]))
    # Dilimler (-inf, e1], (e1, e2], ..., (ek, inf): referansin ustundeki
    # degerler ayri dilime duser; sabit referansta da kayma gorulur.
    index = np.searchsorted(inner, ref, side="left")
    shares = np.bincount(index, minlength=inner.size + 1) / ref.size
    return inner.tolist(), shares.tolist()


def psi_from_bins(
    edges: Sequence[float],
    reference_shares: Sequence[float],
    current: Sequence[float],
    floor: float = 1e-4,
) -> float:
    """Kayitli referans dilimlerine gore PSI hesapla."""
    inner = np.asarray(edges, dtype=np.float64)
    ref_share = np.asarray(reference_shares, dtype=np.float64)
    if ref_share.shape != (inner.size + 1,) or not np.all(np.isfinite(ref_share)):
        raise ValueError("Referans dilimleri gecersiz.")
    cur = _as_array(current, "current")
    cur_index = np.searchsorted(inner, cur, side="left")
    cur_share = np.bincount(cur_index, minlength=inner.size + 1) / cur.size
    ref_share = np.clip(ref_share, floor, None)
    cur_share = np.clip(cur_share, floor, None)
    return float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))


def psi_level(value: float) -> str:
    if value < STABLE_LIMIT:
        return "stable"
    if value <= DRIFT_LIMIT:
        return "warning"
    return "drift"


def flag_rate_change(
    reference: Sequence[bool],
    current: Sequence[bool],
) -> dict[str, float]:
    """Iki donemdeki bayrak (or. OOD) oranlari ve farki."""
    ref = _as_array(reference, "reference")
    cur = _as_array(current, "current")
    reference_rate = float(np.mean(ref != 0))
    current_rate = float(np.mean(cur != 0))
    return {
        "reference_rate": reference_rate,
        "current_rate": current_rate,
        "difference": current_rate - reference_rate,
    }
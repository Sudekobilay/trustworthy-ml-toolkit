"""Tahmin güven politikası: göster, uyar, kaçın ya da insana yönlendir.

Bu modül yalnızca karar kuralını ve eşik seçimi için ölçümü içerir.
Eşikler validation verisiyle seçilmelidir; test verisiyle seçilmemelidir.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum


class TrustStatus(str, Enum):
    RELIABLE = "reliable"  # tahmini göster
    UNCERTAIN = "uncertain"  # tahmini uyarıyla göster
    ABSTAIN = "abstain"  # tahmin verme
    HUMAN_REVIEW = "human_review"  # OOD: insan incelemesine yönlendir


@dataclass(frozen=True)
class AbstentionPolicy:
    """Güven payı = |olasılık - 0.5|. Pay 0 ile 0.5 arasındadır.

    pay >= reliable_margin  -> RELIABLE
    pay >= abstain_margin   -> UNCERTAIN
    aksi halde              -> ABSTAIN
    OOD işaretli kayıt her zaman HUMAN_REVIEW olur.
    """

    abstain_margin: float
    reliable_margin: float

    def __post_init__(self) -> None:
        if not 0.0 <= self.abstain_margin <= self.reliable_margin <= 0.5:
            raise ValueError("0 <= abstain_margin <= reliable_margin <= 0.5 olmalı.")

    def decide(self, probability: float, ood_flagged: bool = False) -> TrustStatus:
        if not 0.0 <= probability <= 1.0:
            raise ValueError("Olasılık 0 ile 1 arasında olmalı.")
        if ood_flagged:
            return TrustStatus.HUMAN_REVIEW
        margin = abs(probability - 0.5)
        if margin >= self.reliable_margin:
            return TrustStatus.RELIABLE
        if margin >= self.abstain_margin:
            return TrustStatus.UNCERTAIN
        return TrustStatus.ABSTAIN


@dataclass(frozen=True)
class SelectivePoint:
    """Bir kaçınma payında kapsama ve yanıtlanan kayıtlardaki doğruluk."""

    abstain_margin: float
    coverage: float
    accuracy: float | None


def selective_curve(
    probabilities: Sequence[float],
    targets: Sequence[int],
    margins: Sequence[float],
) -> list[SelectivePoint]:
    """Her pay için: kaç kayda cevap verilir, onların ne kadarı doğrudur?"""
    if len(probabilities) != len(targets) or not targets:
        raise ValueError("Olasılık ve etiket sayısı eşit ve sıfırdan büyük olmalı.")
    points = []
    for margin in margins:
        if not 0.0 <= margin <= 0.5:
            raise ValueError("Pay 0 ile 0.5 arasında olmalı.")
        answered = correct = 0
        for p, t in zip(probabilities, targets, strict=True):
            if abs(p - 0.5) >= margin:
                answered += 1
                correct += int((p >= 0.5) == bool(t))
        points.append(
            SelectivePoint(
                abstain_margin=margin,
                coverage=answered / len(targets),
                accuracy=correct / answered if answered else None,
            )
        )
    return points

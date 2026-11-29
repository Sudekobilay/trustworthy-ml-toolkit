"""Eşikten bağımsız ikili sınıflandırma metrikleri: ROC-AUC, PR-AUC, güvenilirlik tablosu.

Girdiler pozitif sınıf olasılıkları ve 0/1 etiketlerdir. Ek bağımlılık yoktur.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


def _check(probabilities: Sequence[float], targets: Sequence[int]) -> None:
    if len(probabilities) != len(targets) or not targets:
        raise ValueError("Olasılık ve etiket sayısı eşit ve sıfırdan büyük olmalı.")
    if any(t not in (0, 1) for t in targets):
        raise ValueError("Etiketler yalnızca 0 veya 1 olmalı.")
    if any(not 0.0 <= p <= 1.0 for p in probabilities):
        raise ValueError("Olasılıklar 0 ile 1 arasında olmalı.")


def roc_auc(probabilities: Sequence[float], targets: Sequence[int]) -> float:
    """Rastgele bir pozitifin rastgele bir negatiften yüksek puan alma olasılığı.

    Eşit puanlar yarım sayılır (Mann-Whitney U). Tek sınıf varsa ValueError.
    """
    _check(probabilities, targets)
    positives = sum(targets)
    negatives = len(targets) - positives
    if positives == 0 or negatives == 0:
        raise ValueError("ROC-AUC için iki sınıf da bulunmalı.")
    order = sorted(range(len(probabilities)), key=lambda i: probabilities[i])
    rank_sum = 0.0
    i = 0
    while i < len(order):
        j = i
        while (
            j + 1 < len(order)
            and probabilities[order[j + 1]] == probabilities[order[i]]
        ):
            j += 1
        average_rank = (i + j) / 2 + 1
        rank_sum += average_rank * sum(targets[order[k]] for k in range(i, j + 1))
        i = j + 1
    return (rank_sum - positives * (positives + 1) / 2) / (positives * negatives)


def average_precision(probabilities: Sequence[float], targets: Sequence[int]) -> float:
    """PR-AUC'un adım tanımı (average precision). Eşit puanlar tek eşik sayılır."""
    _check(probabilities, targets)
    positives = sum(targets)
    if positives == 0:
        raise ValueError("Average precision için en az bir pozitif gerekli.")
    order = sorted(range(len(probabilities)), key=lambda i: -probabilities[i])
    tp = fp = 0
    previous_recall = 0.0
    total = 0.0
    i = 0
    while i < len(order):
        j = i
        while (
            j + 1 < len(order)
            and probabilities[order[j + 1]] == probabilities[order[i]]
        ):
            j += 1
        for k in range(i, j + 1):
            if targets[order[k]]:
                tp += 1
            else:
                fp += 1
        recall = tp / positives
        total += (recall - previous_recall) * tp / (tp + fp)
        previous_recall = recall
        i = j + 1
    return total


@dataclass(frozen=True)
class ReliabilityBin:
    """Bir güven aralığında ortalama tahmin ile gerçek pozitif oranı."""

    lower: float
    upper: float
    count: int
    mean_probability: float
    positive_rate: float


def reliability_table(
    probabilities: Sequence[float], targets: Sequence[int], bins: int = 10
) -> list[ReliabilityBin]:
    """Eşit genişlikli aralıklar. Boş aralıklar listede yer almaz."""
    _check(probabilities, targets)
    if bins < 1:
        raise ValueError("bins en az 1 olmalı.")
    groups: list[list[int]] = [[] for _ in range(bins)]
    for index, p in enumerate(probabilities):
        groups[min(int(p * bins), bins - 1)].append(index)
    table = []
    for b, members in enumerate(groups):
        if members:
            table.append(
                ReliabilityBin(
                    lower=b / bins,
                    upper=(b + 1) / bins,
                    count=len(members),
                    mean_probability=sum(probabilities[i] for i in members)
                    / len(members),
                    positive_rate=sum(targets[i] for i in members) / len(members),
                )
            )
    return table

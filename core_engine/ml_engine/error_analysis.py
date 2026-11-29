"""Grup bazlı hata analizi: hangi grupta model daha çok yanılıyor?

Aynı fonksiyon ileride fairness (grup adaleti) raporları için de kullanılabilir.
"""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class GroupErrors:
    """Bir grubun karışıklık sayıları ve oranları. Tanımsız oran None'dır."""

    group: Hashable
    count: int
    positives: int
    error_rate: float
    false_positive_rate: float | None
    false_negative_rate: float | None


def group_errors(
    groups: Sequence[Hashable],
    predictions: Sequence[int],
    targets: Sequence[int],
) -> list[GroupErrors]:
    """Her grup için hata, yanlış pozitif ve yanlış negatif oranı.

    FPR = FP / gerçek negatif, FNR = FN / gerçek pozitif.
    Sonuç, grup anahtarına göre sıralıdır.
    """
    if not len(groups) == len(predictions) == len(targets) or not targets:
        raise ValueError(
            "Grup, tahmin ve etiket sayıları eşit ve sıfırdan büyük olmalı."
        )
    if any(v not in (0, 1) for v in (*predictions, *targets)):
        raise ValueError("Tahmin ve etiketler yalnızca 0 veya 1 olmalı.")

    counts: dict[Hashable, list[int]] = {}
    for group, predicted, actual in zip(groups, predictions, targets, strict=True):
        tp_tn_fp_fn = counts.setdefault(group, [0, 0, 0, 0])
        if predicted and actual:
            tp_tn_fp_fn[0] += 1
        elif not predicted and not actual:
            tp_tn_fp_fn[1] += 1
        elif predicted:
            tp_tn_fp_fn[2] += 1
        else:
            tp_tn_fp_fn[3] += 1

    result = []
    for group in sorted(counts, key=repr):
        tp, tn, fp, fn = counts[group]
        total = tp + tn + fp + fn
        result.append(
            GroupErrors(
                group=group,
                count=total,
                positives=tp + fn,
                error_rate=(fp + fn) / total,
                false_positive_rate=fp / (fp + tn) if fp + tn else None,
                false_negative_rate=fn / (fn + tp) if fn + tp else None,
            )
        )
    return result


def quantile_groups(values: Sequence[float], quantiles: int = 4) -> list[int]:
    """Her değeri 0..quantiles-1 arasında bir dilim numarasına ata.

    Sınırlar sıralı değerlerden alınır; eşit değerler aynı dilime düşer.
    """
    if quantiles < 1 or not values:
        raise ValueError("En az bir değer ve bir dilim gerekli.")
    ordered = sorted(values)
    cuts = [ordered[len(ordered) * k // quantiles] for k in range(1, quantiles)]
    return [sum(value >= cut for cut in cuts) for value in values]

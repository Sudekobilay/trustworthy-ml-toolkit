"""Gruplar arası performans farkları (fairness denetimi).

Bu ölçümler bir modelin "adil" olduğunu kanıtlamaz; yalnızca gruplar arasında
sistematik farkları görünür kılar. Hangi farkın kabul edilebilir olduğu
kullanım alanına bağlı bir karardır.
"""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from dataclasses import dataclass

from core_engine.ml_engine.error_analysis import GroupErrors, group_errors


@dataclass(frozen=True)
class FairnessReport:
    """En yüksek ve en düşük grup arasındaki farklar (0 = fark yok)."""

    groups: list[GroupErrors]
    selection_rates: dict[Hashable, float]
    demographic_parity_gap: float
    false_positive_rate_gap: float | None
    false_negative_rate_gap: float | None
    equalized_odds_gap: float | None
    min_group_size: int
    excluded_groups: list[Hashable]


def _gap(values: list[float | None]) -> float | None:
    present = [v for v in values if v is not None]
    return max(present) - min(present) if len(present) >= 2 else None


def fairness_report(
    groups: Sequence[Hashable],
    predictions: Sequence[int],
    targets: Sequence[int],
    min_group_size: int = 30,
) -> FairnessReport:
    """Seçilme oranı, FPR ve FNR farklarını hesapla.

    - Demografik eşitlik farkı: gruplar arası pozitif tahmin oranı farkı.
    - Eşitlenmiş olasılıklar farkı: FPR farkı ile FNR farkının büyüğü.
    min_group_size altındaki gruplar, gürültülü oldukları için farklara
    katılmaz ve excluded_groups içinde raporlanır.
    """
    if min_group_size < 1:
        raise ValueError("min_group_size en az 1 olmalı.")
    rows = group_errors(groups, predictions, targets)

    predicted_positive: dict[Hashable, int] = {}
    for group, predicted in zip(groups, predictions, strict=True):
        predicted_positive[group] = predicted_positive.get(group, 0) + predicted

    included = [row for row in rows if row.count >= min_group_size]
    excluded = [row.group for row in rows if row.count < min_group_size]
    if len(included) < 2:
        raise ValueError(
            "Karşılaştırma için yeterli büyüklükte en az iki grup gerekli."
        )

    selection = {row.group: predicted_positive[row.group] / row.count for row in rows}
    fpr_gap = _gap([row.false_positive_rate for row in included])
    fnr_gap = _gap([row.false_negative_rate for row in included])
    odds = [gap for gap in (fpr_gap, fnr_gap) if gap is not None]

    return FairnessReport(
        groups=rows,
        selection_rates=selection,
        demographic_parity_gap=_gap([selection[row.group] for row in included]) or 0.0,
        false_positive_rate_gap=fpr_gap,
        false_negative_rate_gap=fnr_gap,
        equalized_odds_gap=max(odds) if odds else None,
        min_group_size=min_group_size,
        excluded_groups=excluded,
    )

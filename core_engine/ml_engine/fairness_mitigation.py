"""Post-processing fairness mitigation: group-specific decision thresholds.

Thresholds are fitted on VALIDATION probabilities and applied unchanged to
TEST. Two criteria are supported:

* ``demographic_parity``: each group's selection rate is moved as close as
  possible to the overall selection rate at the default threshold.
* ``equal_opportunity``: each group's true positive rate is moved as close as
  possible to the overall TPR at the default threshold.

Groups smaller than ``min_group_size`` (or lacking positives for
``equal_opportunity``) keep the default threshold. Ties are broken by the
threshold closest to the default. This is a mitigation aid, not proof of
fairness; it trades some accuracy for smaller gaps and uses the group
attribute at decision time, which may not be permitted in every setting.
"""

from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from core_engine.ml_engine.fairness import fairness_report

CRITERIA = ("demographic_parity", "equal_opportunity")


def _arrays(
    probabilities: Sequence[float] | NDArray,
    targets: Sequence[int] | NDArray,
    groups: Sequence[Hashable],
) -> tuple[NDArray[np.float64], NDArray[np.int64], list[Hashable]]:
    probs = np.asarray(probabilities, dtype=np.float64).reshape(-1)
    labels = np.asarray(targets, dtype=np.int64).reshape(-1)
    group_list = list(groups)
    if not (probs.size == labels.size == len(group_list)) or probs.size == 0:
        raise ValueError("probabilities, targets and groups must align.")
    if not np.isfinite(probs).all() or ((probs < 0) | (probs > 1)).any():
        raise ValueError("probabilities must be finite and in [0, 1].")
    if not np.isin(labels, (0, 1)).all():
        raise ValueError("targets must be 0 or 1.")
    return probs, labels, group_list


def _rate(probs: NDArray, labels: NDArray, threshold: float, criterion: str) -> float:
    decided = probs >= threshold
    if criterion == "demographic_parity":
        return float(decided.mean())
    return float(decided[labels == 1].mean())


def fit_group_thresholds(
    probabilities: Sequence[float] | NDArray,
    targets: Sequence[int] | NDArray,
    groups: Sequence[Hashable],
    criterion: str = "equal_opportunity",
    default_threshold: float = 0.5,
    min_group_size: int = 30,
) -> dict[str, object]:
    """Return ``{"thresholds": {group: t}, "target_rate": r, ...}``."""
    if criterion not in CRITERIA:
        raise ValueError(f"criterion must be one of {CRITERIA}.")
    if not 0.0 < default_threshold < 1.0:
        raise ValueError("default_threshold must be in (0, 1).")
    probs, labels, group_list = _arrays(probabilities, targets, groups)
    if criterion == "equal_opportunity" and labels.sum() == 0:
        raise ValueError("equal_opportunity needs positive targets.")
    target_rate = _rate(probs, labels, default_threshold, criterion)
    group_array = np.empty(len(group_list), dtype=object)
    group_array[:] = group_list

    thresholds: dict[Hashable, float] = {}
    for group in dict.fromkeys(group_list):
        mask = group_array == group
        g_probs, g_labels = probs[mask], labels[mask]
        if mask.sum() < min_group_size or (
            criterion == "equal_opportunity" and g_labels.sum() == 0
        ):
            thresholds[group] = float(default_threshold)
            continue
        # Candidate thresholds: every observed score, just above the max, and
        # the default; ">= t" means each candidate is a distinct operating point.
        candidates = np.unique(
            np.concatenate(
                [g_probs, [default_threshold, np.nextafter(g_probs.max(), 2.0)]]
            )
        )
        best = min(
            candidates.tolist(),
            key=lambda t: (
                abs(_rate(g_probs, g_labels, t, criterion) - target_rate),
                abs(t - default_threshold),
            ),
        )
        thresholds[group] = float(best)
    return {
        "criterion": criterion,
        "default_threshold": float(default_threshold),
        "target_rate": target_rate,
        "min_group_size": min_group_size,
        "thresholds": thresholds,
    }


def apply_group_thresholds(
    probabilities: Sequence[float] | NDArray,
    groups: Sequence[Hashable],
    thresholds: Mapping[Hashable, float],
    default_threshold: float = 0.5,
) -> NDArray[np.int64]:
    """Decisions ``prob >= threshold[group]``; unseen groups use the default."""
    probs = np.asarray(probabilities, dtype=np.float64).reshape(-1)
    if probs.size != len(groups):
        raise ValueError("probabilities and groups must align.")
    limits = np.array(
        [thresholds.get(g, default_threshold) for g in groups], dtype=np.float64
    )
    return (probs >= limits).astype(np.int64)


def decision_summary(
    predictions: NDArray, targets: NDArray, groups: Sequence[Hashable],
    min_group_size: int = 30,
) -> dict[str, object]:
    preds = np.asarray(predictions, dtype=np.int64)
    labels = np.asarray(targets, dtype=np.int64)
    report = fairness_report(
        list(groups), preds.tolist(), labels.tolist(), min_group_size=min_group_size
    )
    tpr_gap = report.false_negative_rate_gap  # TPR gap == FNR gap
    return {
        "accuracy": float((preds == labels).mean()),
        "demographic_parity_gap": report.demographic_parity_gap,
        "equal_opportunity_gap": tpr_gap,
        "equalized_odds_gap": report.equalized_odds_gap,
        "selection_rates": {str(k): v for k, v in report.selection_rates.items()},
        "excluded_groups": [str(g) for g in report.excluded_groups],
    }


def mitigate_with_group_thresholds(
    validation_probabilities: Sequence[float] | NDArray,
    validation_targets: Sequence[int] | NDArray,
    validation_groups: Sequence[Hashable],
    test_probabilities: Sequence[float] | NDArray,
    test_targets: Sequence[int] | NDArray,
    test_groups: Sequence[Hashable],
    criterion: str = "equal_opportunity",
    tolerance: float = 0.05,
    default_threshold: float = 0.5,
    min_group_size: int = 30,
) -> dict[str, object]:
    """Fit thresholds on validation, report before/after on validation+test."""
    fitted = fit_group_thresholds(
        validation_probabilities, validation_targets, validation_groups,
        criterion, default_threshold, min_group_size,
    )
    thresholds = fitted["thresholds"]
    gap_key = (
        "demographic_parity_gap"
        if criterion == "demographic_parity"
        else "equal_opportunity_gap"
    )
    result: dict[str, object] = {
        "criterion": criterion,
        "tolerance": tolerance,
        "default_threshold": default_threshold,
        "target_rate": fitted["target_rate"],
        "thresholds": {str(g): t for g, t in thresholds.items()},  # type: ignore[union-attr]
        "fit_split": "validation",
    }
    for name, probs, labels, groups in (
        ("validation", validation_probabilities, validation_targets, validation_groups),
        ("test", test_probabilities, test_targets, test_groups),
    ):
        p, y, g = _arrays(probs, labels, groups)
        before = decision_summary(
            (p >= default_threshold).astype(np.int64), y, g, min_group_size
        )
        after = decision_summary(
            apply_group_thresholds(p, g, thresholds, default_threshold),  # type: ignore[arg-type]
            y, g, min_group_size,
        )
        gap = after[gap_key]
        result[name] = {
            "count": int(y.size),
            "before": before,
            "after": after,
            "within_tolerance": None if gap is None else bool(gap <= tolerance + 1e-12),
        }
    return result

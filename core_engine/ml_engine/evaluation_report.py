"""Model degerlendirme raporu: validation ve test metrikleri.

Rapor JSON olarak yazilir ve modelin manifest SHA-256 ozetine baglanir.
Baska bir modelle yuklenirse reddedilir. Var olan rapor uzerine yazilmaz.
"""

from __future__ import annotations

import json
from collections.abc import Hashable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from core_engine.ml_engine.abstention import selective_curve
from core_engine.ml_engine.calibration import (
    brier_score,
    expected_calibration_error,
)
from core_engine.ml_engine.environment import environment_info
from core_engine.ml_engine.fairness import fairness_report
from core_engine.ml_engine.ranking_metrics import average_precision, roc_auc
from core_engine.ml_engine.registry import manifest_sha256
from core_engine.security.integrity import IntegrityError

REPORT_NAME = "evaluation_report.json"
SCHEMA_VERSION = 1
MARGINS = (0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4)
MIN_SLICE_SAMPLES = 30


def slice_metrics(
    probabilities: Sequence[float],
    targets: Sequence[int],
    values: Sequence[Hashable],
    min_samples: int = MIN_SLICE_SAMPLES,
) -> dict[str, dict[str, object]]:
    """Per-value metrics of one categorical column.

    ``n`` and ``positive_rate`` are always reported. A slice is ``reliable``
    only when it has at least ``min_samples`` rows and both classes; otherwise
    ROC-AUC, PR-AUC and ECE are ``None`` (Brier needs no minimum but is also
    ``None`` below the threshold so unreliable numbers are not over-read).
    """
    if min_samples < 1:
        raise ValueError("min_samples en az 1 olmali.")
    if not (len(probabilities) == len(targets) == len(values)):
        raise ValueError("Olasilik, etiket ve dilim sayilari esit olmali.")
    buckets: dict[str, tuple[list[float], list[int]]] = {}
    for prob, target, value in zip(probabilities, targets, values, strict=True):
        probs, labels = buckets.setdefault(str(value), ([], []))
        probs.append(float(prob))
        labels.append(int(target))
    result: dict[str, dict[str, object]] = {}
    for key in sorted(buckets):
        probs, labels = buckets[key]
        n, positives = len(labels), sum(labels)
        reliable = n >= min_samples and 0 < positives < n
        entry: dict[str, object] = {
            "n": n,
            "positive_rate": positives / n,
            "reliable": reliable,
            "roc_auc": None,
            "pr_auc": None,
            "brier": None,
            "ece": None,
        }
        if reliable:
            entry["roc_auc"] = roc_auc(probs, labels)
            entry["pr_auc"] = average_precision(probs, labels)
            entry["brier"] = brier_score(np.array(probs), np.array(labels))
            entry["ece"] = expected_calibration_error(np.array(probs), np.array(labels))
        result[key] = entry
    return result


def split_metrics(
    probabilities: Sequence[float],
    targets: Sequence[int],
    groups: Sequence[Hashable],
    group_name: str = "category",
    slices: Mapping[str, Sequence[Hashable]] | None = None,
    min_slice_samples: int = MIN_SLICE_SAMPLES,
) -> dict[str, object]:
    """Tek bolum icin siralama, kalibrasyon, fairness ve kacinma olcumleri."""
    probs = [float(p) for p in probabilities]
    labels = [int(t) for t in targets]
    if not probs or len(probs) != len(labels) or len(labels) != len(groups):
        raise ValueError(
            "Olasilik, etiket ve grup sayilari esit ve sifirdan buyuk olmali."
        )

    columns: dict[str, Sequence[Hashable]] = {group_name: list(groups)}
    columns.update(slices or {})
    for name, column in columns.items():
        if len(column) != len(labels):
            raise ValueError(f"Dilim sutunu uzunlugu uyusmuyor: {name}")

    predictions = [int(p >= 0.5) for p in probs]
    fair = fairness_report(list(groups), predictions, labels)

    return {
        "count": len(labels),
        "positive_rate": sum(labels) / len(labels),
        "roc_auc": roc_auc(probs, labels),
        "pr_auc": average_precision(probs, labels),
        "brier": brier_score(np.array(probs), np.array(labels)),
        "ece": expected_calibration_error(np.array(probs), np.array(labels)),
        "fairness": {
            "group": group_name,
            "selection_rates": {
                str(key): value for key, value in fair.selection_rates.items()
            },
            "demographic_parity_gap": fair.demographic_parity_gap,
            "false_positive_rate_gap": fair.false_positive_rate_gap,
            "false_negative_rate_gap": fair.false_negative_rate_gap,
            "equalized_odds_gap": fair.equalized_odds_gap,
            "excluded_groups": [str(group) for group in fair.excluded_groups],
        },
        "abstention": [
            {
                "abstain_margin": point.abstain_margin,
                "coverage": point.coverage,
                "accuracy": point.accuracy,
            }
            for point in selective_curve(probs, labels, MARGINS)
        ],
        "slices": {
            "min_samples": min_slice_samples,
            "columns": {
                name: slice_metrics(probs, labels, column, min_slice_samples)
                for name, column in columns.items()
            },
        },
    }


def write_report(
    out_dir: Path,
    model_sha256: str,
    splits: Mapping[str, Mapping[str, object]],
) -> Path:
    """Raporu yaz; ayni klasorde rapor varsa hata ver."""
    path = Path(out_dir) / REPORT_NAME
    if path.exists():
        raise FileExistsError("Rapor zaten var; uzerine yazilmaz.")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": SCHEMA_VERSION,
        "model_sha256": model_sha256,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "splits": dict(splits),
        "environment": environment_info(),
    }
    path.write_text(
        json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8"
    )
    return path


def load_report(report_dir: Path, run_dir: Path) -> dict[str, object]:
    """Raporu oku; surum veya model kimligi uyusmazsa reddet."""
    path = Path(report_dir) / REPORT_NAME
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise IntegrityError("Rapor bicimi gecersiz.")
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise IntegrityError("Desteklenmeyen rapor surumu.")
    if payload.get("model_sha256") != manifest_sha256(run_dir):
        raise IntegrityError("Rapor bu modele ait degil.")
    return payload
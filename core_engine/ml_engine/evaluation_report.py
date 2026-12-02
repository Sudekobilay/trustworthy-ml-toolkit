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
from core_engine.ml_engine.fairness import fairness_report
from core_engine.ml_engine.ranking_metrics import average_precision, roc_auc
from core_engine.ml_engine.registry import manifest_sha256
from core_engine.security.integrity import IntegrityError

REPORT_NAME = "evaluation_report.json"
SCHEMA_VERSION = 1
MARGINS = (0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4)


def split_metrics(
    probabilities: Sequence[float],
    targets: Sequence[int],
    groups: Sequence[Hashable],
    group_name: str = "category",
) -> dict[str, object]:
    """Tek bolum icin siralama, kalibrasyon, fairness ve kacinma olcumleri."""
    probs = [float(p) for p in probabilities]
    labels = [int(t) for t in targets]
    if not probs or len(probs) != len(labels) or len(labels) != len(groups):
        raise ValueError(
            "Olasilik, etiket ve grup sayilari esit ve sifirdan buyuk olmali."
        )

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
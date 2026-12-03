"""Drift referans dosyasi: validation dagiliminin ozetini modele bagli saklar.

Dosya ham veriyi degil, yalnizca dilim sinirlarini ve paylarini icerir.
Baska bir modelle yuklenirse reddedilir. Var olan dosyanin uzerine yazilmaz.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from core_engine.ml_engine.drift import reference_bins
from core_engine.ml_engine.registry import manifest_sha256
from core_engine.security.integrity import IntegrityError

REFERENCE_NAME = "drift_reference.json"
SCHEMA_VERSION = 1


def build_reference(
    model_sha256: str,
    probabilities: Sequence[float],
    calibrated: bool,
    ood_scores: Sequence[float] | None = None,
    ood_flags: Sequence[bool] | None = None,
    ood_bundle_sha256: str | None = None,
    bins: int = 10,
    feature_values: Mapping[str, Sequence[float]] | None = None,
    calibration_sha256: str | None = None,
    lineage: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Referans ozetini olustur (dosyaya yazmaz).

    calibration_sha256: identity of the calibration bundle used for the
    reference probabilities (None when uncalibrated). It is always written,
    so the API separates traces by calibration bundle hash instead of only
    the calibrated flag; older references without the key keep the flag.
    lineage: optional dataset/schema/split hashes of the reference data.

    feature_values verilirse sayisal ozellik basina dilimler de eklenir
    ("features"). Eski referanslarda bu alan yoktur; API bolumu atlar.
    """
    edges, shares = reference_bins(probabilities, bins)
    payload: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "model_sha256": model_sha256,
        "calibrated": bool(calibrated),
        "calibration_sha256": calibration_sha256,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "probability": {"count": len(probabilities), "edges": edges, "shares": shares},
        "ood": None,
    }
    if ood_scores is not None:
        if ood_flags is None or len(ood_flags) != len(ood_scores):
            raise ValueError("OOD skor ve bayrak sayisi eslesmeli.")
        score_edges, score_shares = reference_bins(ood_scores, bins)
        payload["ood"] = {
            "bundle_sha256": ood_bundle_sha256,
            "count": len(ood_scores),
            "edges": score_edges,
            "shares": score_shares,
            "flag_rate": float(np.mean(np.asarray(ood_flags, dtype=bool))),
        }
    if calibration_sha256 is not None and not calibrated:
        raise ValueError("calibration_sha256 requires calibrated=True.")
    if lineage is not None:
        payload["lineage"] = dict(lineage)
    if feature_values is not None:
        features: dict[str, object] = {}
        for name, values in feature_values.items():
            if not isinstance(name, str) or not name:
                raise ValueError("Ozellik adi bos olmayan metin olmali.")
            feature_edges, feature_shares = reference_bins(values, bins)
            features[name] = {
                "count": len(values),
                "edges": feature_edges,
                "shares": feature_shares,
            }
        payload["features"] = features
    return payload


def write_reference(out_dir: Path, payload: dict[str, object]) -> Path:
    """Referansi yaz; ayni klasorde dosya varsa hata ver."""
    path = Path(out_dir) / REFERENCE_NAME
    if path.exists():
        raise FileExistsError("Drift referansi zaten var; uzerine yazilmaz.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    return path


def load_reference(reference_dir: Path, run_dir: Path) -> dict[str, object]:
    """Referansi oku; surum veya model kimligi uyusmazsa reddet."""
    path = Path(reference_dir) / REFERENCE_NAME
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise IntegrityError("Drift referansi bicimi gecersiz.")
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise IntegrityError("Desteklenmeyen drift referansi surumu.")
    if payload.get("model_sha256") != manifest_sha256(run_dir):
        raise IntegrityError("Drift referansi bu modele ait degil.")
    return payload

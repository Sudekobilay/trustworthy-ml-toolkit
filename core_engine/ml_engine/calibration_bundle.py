"""Modele bagli kalibrasyon paketini dogrulayarak yukleme ve uygulama.

Paket examples/build_bound_calibration.py ile uretilir. Manifest, model
baglantisi ve dosya ozetleri dogrulanmadan paket kullanilmaz.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from core_engine.ml_engine.calibration import TemperatureScaler
from core_engine.security.integrity import IntegrityError, verify_manifest

MODEL_FILES = ["model_state.pt", "preprocessing.json", "report.json"]
CALIBRATION_FILES = ["calibration.json", "binding.json"]
_EPS = 1e-12


@dataclass(frozen=True)
class LoadedCalibration:
    """Dogrulanmis sicaklik olcekleyici ve paketin degismez kimligi."""

    scaler: TemperatureScaler
    bundle_sha256: str


def load_bound_calibration(
    calibration_directory: str | Path,
    model_directory: str | Path,
) -> LoadedCalibration:
    """Paketi yukle; dosyalar veya model baglantisi uyusmazsa hata ver."""
    root = Path(calibration_directory).resolve()
    model_root = Path(model_directory).resolve()

    manifest_bytes = (root / "integrity_manifest.json").read_bytes()
    verify_manifest(
        root,
        json.loads(manifest_bytes.decode("utf-8")),
        expected_files=CALIBRATION_FILES,
    )

    binding = json.loads((root / "binding.json").read_text(encoding="utf-8"))
    if not isinstance(binding, dict) or binding.get("format_version") != 1:
        raise ValueError("Desteklenmeyen kalibrasyon baglama bicimi.")

    model_binding = binding.get("model_binding")
    if (
        not isinstance(model_binding, dict)
        or model_binding.get("artifact_id") != model_root.name
    ):
        raise IntegrityError("Kalibrasyon paketinin model kimligi eslesmiyor.")

    # Mevcut model, kalibrasyon hazirlanirken kullanilan dosyalarla ayni olmali.
    verify_manifest(
        model_root,
        {
            "format_version": 1,
            "algorithm": "sha256",
            "files": model_binding.get("files"),
        },
        expected_files=MODEL_FILES,
    )

    return LoadedCalibration(
        scaler=TemperatureScaler.load(root / "calibration.json"),
        bundle_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
    )


def calibrate_probabilities(
    scaler: TemperatureScaler,
    probabilities: NDArray,
) -> NDArray[np.float64]:
    """Ham olasiliklari logit'e cevirip sicaklik olceklemesi uygula."""
    values = np.clip(np.asarray(probabilities, dtype=np.float64), _EPS, 1 - _EPS)
    logits = np.log(values / (1.0 - values))
    return scaler.predict_proba(logits)

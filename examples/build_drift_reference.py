"""Validation verisinden modele bagli drift referansi uret.

Ornek:
  python examples/build_drift_reference.py --run-dir artifacts/runs/<id> \
      --ood-dir artifacts/ood/<id> [--calibration-dir artifacts/calibration/<id>] \
      [--with-features]

--with-features: sayisal ozellik basina dilimler de eklenir; API, girdiler
saklaniyorsa (ML_STORE_INPUTS) ozellik bazli PSI raporlar.

Sunucu kalibrasyonla calisiyorsa referans da kalibrasyonla uretilmelidir;
API yalnizca ayni kalibrasyon paketine (calibration_sha256) ait kayitlari
karsilastirir; referans veri soyu (dataset/split hash) de kaydedilir.
Cikti: artifacts/drift/<run>/drift_reference.json (var olanin uzerine yazilmaz).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from drift_report import _reference

from core_engine.ml_engine.artifacts import load_verified_artifacts
from core_engine.ml_engine.calibration_bundle import (
    calibrate_probabilities,
    load_bound_calibration,
)
from core_engine.ml_engine.drift_reference import build_reference, write_reference
from core_engine.ml_engine.lineage import read_run_lineage_summary
from core_engine.ml_engine.registry import manifest_sha256
from core_engine.ml_engine.run_outputs import split_dataset
from core_engine.security.ood_bundle import load_bound_ood


def _feature_values(run_dir: Path, feature_names: tuple[str, ...]) -> dict[str, list[float]]:
    """Validation bolumunun ham sayisal ozellik degerleri (OOD ile ayni girdi)."""
    report = load_verified_artifacts(run_dir).report
    dataset = split_dataset(report, "validation")
    values: dict[str, list[float]] = {name: [] for name in feature_names}
    for batch in dataset:
        numerical = batch["numerical"].numpy()
        for column, name in enumerate(feature_names):
            values[name].extend(float(v) for v in numerical[:, column])
    return values


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--ood-dir", type=Path, required=True)
    parser.add_argument("--calibration-dir", type=Path, default=None)
    parser.add_argument("--with-features", action="store_true")
    parser.add_argument("--out-root", type=Path, default=Path("artifacts/drift"))
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    ood_dir = args.ood_dir.resolve()
    probabilities, scores, flags = _reference(run_dir, ood_dir)
    calibrated = args.calibration_dir is not None
    calibration_sha256 = None
    if calibrated:
        calibration = load_bound_calibration(args.calibration_dir.resolve(), run_dir)
        probabilities = calibrate_probabilities(
            calibration.scaler, np.asarray(probabilities)
        ).tolist()
        calibration_sha256 = calibration.bundle_sha256

    ood_bundle = load_bound_ood(ood_dir, run_dir)
    payload = build_reference(
        manifest_sha256(run_dir),
        probabilities,
        calibrated,
        ood_scores=scores,
        ood_flags=flags,
        ood_bundle_sha256=ood_bundle.bundle_sha256,
        feature_values=(
            _feature_values(run_dir, ood_bundle.feature_names)
            if args.with_features
            else None
        ),
        calibration_sha256=calibration_sha256,
        lineage=read_run_lineage_summary(run_dir),
    )
    path = write_reference(args.out_root / run_dir.name, payload)
    print(f"YAZILDI: {path}")
    print(f"Kayit: {len(probabilities)} | kalibre: {calibrated}")


if __name__ == "__main__":
    main()

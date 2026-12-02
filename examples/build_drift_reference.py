"""Validation verisinden modele bagli drift referansi uret.

Ornek:
  python examples/build_drift_reference.py --run-dir artifacts/runs/<id> \
      --ood-dir artifacts/ood/<id> [--calibration-dir artifacts/calibration/<id>]

Sunucu kalibrasyonla calisiyorsa referans da kalibrasyonla uretilmelidir;
API yalnizca ayni kalibrasyon durumundaki kayitlari karsilastirir.
Cikti: artifacts/drift/<run>/drift_reference.json (var olanin uzerine yazilmaz).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from drift_report import _reference

from core_engine.ml_engine.calibration_bundle import (
    calibrate_probabilities,
    load_bound_calibration,
)
from core_engine.ml_engine.drift_reference import build_reference, write_reference
from core_engine.ml_engine.registry import manifest_sha256
from core_engine.security.ood_bundle import load_bound_ood


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--ood-dir", type=Path, required=True)
    parser.add_argument("--calibration-dir", type=Path, default=None)
    parser.add_argument("--out-root", type=Path, default=Path("artifacts/drift"))
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    ood_dir = args.ood_dir.resolve()
    probabilities, scores, flags = _reference(run_dir, ood_dir)
    calibrated = args.calibration_dir is not None
    if calibrated:
        calibration = load_bound_calibration(args.calibration_dir.resolve(), run_dir)
        probabilities = calibrate_probabilities(
            calibration.scaler, np.asarray(probabilities)
        ).tolist()

    payload = build_reference(
        manifest_sha256(run_dir),
        probabilities,
        calibrated,
        ood_scores=scores,
        ood_flags=flags,
        ood_bundle_sha256=load_bound_ood(ood_dir, run_dir).bundle_sha256,
    )
    path = write_reference(args.out_root / run_dir.name, payload)
    print(f"YAZILDI: {path}")
    print(f"Kayit: {len(probabilities)} | kalibre: {calibrated}")


if __name__ == "__main__":
    main()

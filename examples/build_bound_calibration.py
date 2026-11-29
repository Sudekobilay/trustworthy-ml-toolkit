"""Modele bağlı sıcaklık ölçekleme (kalibrasyon) paketi oluştur.

Validation bölümü kayıt kimliğine göre ikiye ayrılır:
- çift kimlikler: T öğrenilir (kalibrasyon),
- tek kimlikler: öğrenilen T'nin etkisi dürüstçe ölçülür (kontrol).
Test bölümü kullanılmaz. Mevcut model dosyaları değiştirilmez.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from core_engine.data_pipeline.dataset import SyntheticParquetDataset
from core_engine.data_pipeline.splitting import SplitConfig
from core_engine.features.prepared_batches import prepared_batches
from core_engine.ml_engine.artifacts import load_verified_artifacts
from core_engine.ml_engine.calibration import (
    TemperatureScaler,
    brier_score,
    expected_calibration_error,
)
from core_engine.security.integrity import (
    IntegrityError,
    build_manifest,
    sha256_file,
    verify_manifest,
)

MODEL_FILES = ["model_state.pt", "preprocessing.json", "report.json"]
CALIBRATION_FILES = ["calibration.json", "binding.json"]


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-values))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()

    run_directory = args.run_dir.resolve()
    loaded = load_verified_artifacts(run_directory)
    report = loaded.report

    provenance = report.get("preprocessing_provenance")
    source = provenance.get("source") if isinstance(provenance, dict) else None
    if not isinstance(source, dict) or not isinstance(source.get("sha256"), str):
        raise ValueError("Model raporunda veri kaynağı özeti gerekli.")

    data_path = Path(report["data_path"]).resolve()
    source_hash = sha256_file(data_path)
    if source_hash != source["sha256"]:
        raise IntegrityError("Veri dosyası modelin eğitim kaynağıyla eşleşmiyor.")

    model_reference = build_manifest(run_directory, MODEL_FILES)
    config = SplitConfig(**report["split_config"])

    validation = SyntheticParquetDataset(
        data_path,
        split="validation",
        split_config=config,
    )

    ids_parts, logit_parts, target_parts = [], [], []
    loaded.model.eval()
    with torch.inference_mode():
        for batch in prepared_batches(validation, loaded.scaler):
            logits = loaded.model(batch["numerical"], batch["categorical"])
            ids_parts.append(batch["record_id"].numpy())
            logit_parts.append(logits.numpy().astype(np.float64))
            target_parts.append(batch["target"].numpy().astype(np.float64))

    ids = np.concatenate(ids_parts)
    logits = np.concatenate(logit_parts)
    targets = np.concatenate(target_parts)

    fit_mask = ids % 2 == 0
    control_mask = ~fit_mask

    scaler = TemperatureScaler.fit(logits[fit_mask], targets[fit_mask])

    control_logits = logits[control_mask]
    control_targets = targets[control_mask]
    raw = _sigmoid(control_logits)
    calibrated = scaler.predict_proba(control_logits)

    # Kalibrasyon kararları değiştirmemeli.
    if not np.array_equal(raw >= 0.5, calibrated >= 0.5):
        raise AssertionError("Kalibrasyon sınıf kararlarını değiştirdi.")

    evaluation = {
        "control_samples": int(control_mask.sum()),
        "ece_before": expected_calibration_error(raw, control_targets),
        "ece_after": expected_calibration_error(calibrated, control_targets),
        "brier_before": brier_score(raw, control_targets),
        "brier_after": brier_score(calibrated, control_targets),
        "ece_bins": 10,
    }

    # İşlem sırasında kaynakların değişmediğini yeniden kontrol et.
    if sha256_file(data_path) != source_hash:
        raise IntegrityError("Veri dosyası kalibrasyon sırasında değişti.")
    verify_manifest(run_directory, model_reference, expected_files=MODEL_FILES)

    root = Path("artifacts/calibration")
    root.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="bound_", dir=root))

    scaler.save(directory / "calibration.json")
    if TemperatureScaler.load(directory / "calibration.json") != scaler:
        raise AssertionError("Kaydedilen kalibrasyon geri okunamadı.")

    binding = {
        "format_version": 1,
        "feature_names": report["feature_names"],
        "split_config": asdict(config),
        "split_algorithm": "record-split-v1",
        "calibration_selection": "validation_record_id_even",
        "control_selection": "validation_record_id_odd",
        "source_sha256": source_hash,
        "model_binding": {
            "artifact_id": run_directory.name,
            "files": model_reference["files"],
        },
        "evaluation": evaluation,
        "test_evaluated": False,
    }
    (directory / "binding.json").write_text(
        json.dumps(binding, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    manifest = build_manifest(directory, CALIBRATION_FILES)
    (directory / "integrity_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )

    print("Bağlanan model:", run_directory.name)
    print(f"Öğrenilen sıcaklık (T): {scaler.temperature:.4f}")
    print(f"Kalibrasyon kaydı: {scaler.calibration_samples}")
    print(f"Kontrol kaydı: {evaluation['control_samples']}")
    print(f"ECE   önce: {evaluation['ece_before']:.4f}  sonra: {evaluation['ece_after']:.4f}")
    print(f"Brier önce: {evaluation['brier_before']:.4f}  sonra: {evaluation['brier_after']:.4f}")
    print("Sınıf kararları: DEĞİŞMEDİ")
    print("Kalibrasyon paket klasörü:", directory)
    print("Son test bölümü kullanılmadı.")


if __name__ == "__main__":
    main()

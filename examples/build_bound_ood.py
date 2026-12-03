"""Modelin veri kökeniyle eşleşen bir OOD paketi oluştur.

Train/validation bölümleri eğitimdeki ayrımla aynıdır (run_outputs.split_dataset):
şemalı modellerde grup ayrımı (split_group_column) da uygulanır.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from dataclasses import asdict
from pathlib import Path

import numpy as np

from core_engine.data_pipeline.splitting import SplitConfig
from core_engine.ml_engine.artifacts import load_verified_artifacts
from core_engine.ml_engine.run_outputs import split_dataset
from core_engine.security.integrity import (
    IntegrityError,
    build_manifest,
    sha256_file,
    verify_manifest,
)
from core_engine.security.ood import MahalanobisDetector
from core_engine.security.ood_threshold import QuantileOODThreshold

FEATURE_NAMES = ["feature_1", "feature_2"]  # synthetic runs


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out-root", type=Path, default=Path("artifacts/ood"))
    args = parser.parse_args(argv)

    run_directory = args.run_dir.resolve()

    # Model paketi önce mevcut manifestiyle kontrol edilir.
    artifacts = load_verified_artifacts(run_directory)
    report = artifacts.report

    provenance = report.get("preprocessing_provenance")

    if not isinstance(provenance, dict):
        raise ValueError("Model raporunda ön işleme köken kaydı gerekli.")

    feature_names = report.get("feature_names")
    if not isinstance(feature_names, list) or not feature_names:
        raise ValueError("Modelin sayısal özellikleri eksik.")
    if "dataset_schema" not in report and feature_names != FEATURE_NAMES:
        raise ValueError("Modelin sayısal özellikleri beklenen sırada değil.")

    split_algorithm = report.get("split_algorithm", "record-split-v1")
    if (
        provenance.get("feature_names") != feature_names
        or provenance.get("fit_split") != "train"
        or provenance.get("split_algorithm", split_algorithm) != split_algorithm
    ):
        raise ValueError("Ön işleme köken bilgisi uyumsuz.")

    if provenance.get("split_config", report.get("split_config")) != report.get(
        "split_config"
    ):
        raise ValueError("Model ve ön işleme veri ayrımları eşleşmiyor.")

    source = provenance.get("source")

    if not isinstance(source, dict):
        raise ValueError("Kaynak veri bilgisi eksik.")

    data_path = Path(report["data_path"]).resolve()
    source_hash = sha256_file(data_path)

    if source_hash != source.get("sha256"):
        raise IntegrityError("Veri dosyası modelin eğitim kaynağıyla eşleşmiyor.")

    # Model paketinin başlangıç özetlerini referans al.
    model_files = ["model_state.pt", "preprocessing.json", "report.json"]
    model_reference = build_manifest(run_directory, model_files)

    config = SplitConfig(**report["split_config"])

    training = split_dataset(report, "train")
    detector = MahalanobisDetector().fit(
        batch["numerical"].numpy() for batch in training
    )

    if detector.n_samples_seen_ != provenance.get("training_samples"):
        raise ValueError("OOD ve ön işleme eğitim kayıt sayıları eşleşmiyor.")

    validation = split_dataset(report, "validation")

    calibration_parts: list[np.ndarray] = []
    control_parts: list[np.ndarray] = []
    shifted_parts: list[np.ndarray] = []

    for batch in validation:
        ids = batch["record_id"].numpy()
        values = batch["numerical"].numpy().astype(np.float64)
        scores = detector.score_samples(values)

        calibration_mask = ids % 2 == 0
        control_mask = ~calibration_mask

        calibration_parts.append(scores[calibration_mask])
        control_parts.append(scores[control_mask])

        if control_mask.any():
            shifted_parts.append(
                detector.score_samples(values[control_mask] + 4.0)
            )

    calibration_scores = np.concatenate(calibration_parts)
    control_scores = np.concatenate(control_parts)
    shifted_scores = np.concatenate(shifted_parts)

    policy = QuantileOODThreshold.from_scores(
        calibration_scores,
        target_tail_fraction=0.01,
    )
    normal_flags = policy.flag(control_scores)
    shifted_flags = policy.flag(shifted_scores)

    # İşlem sırasında kaynakların değişmediğini yeniden kontrol et.
    if sha256_file(data_path) != source_hash:
        raise IntegrityError("Veri dosyası OOD hazırlığı sırasında değişti.")

    verify_manifest(
        run_directory,
        model_reference,
        expected_files=model_files,
    )

    root = args.out_root
    root.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="bound_", dir=root))

    detector.save(directory / "detector.json")

    record = {
        "format_version": 1,
        "feature_names": feature_names,
        "input_space": "raw_numerical",
        "score_type": "squared_mahalanobis",
        "comparison": "strictly_greater",
        "threshold_policy": asdict(policy),
        "training_samples": detector.n_samples_seen_,
        "split_config": asdict(config),
        "split_algorithm": split_algorithm,
        "calibration_selection": "validation_record_id_even",
        "control_selection": "validation_record_id_odd",
        "source_sha256": source_hash,
        "model_binding": {
            "artifact_id": run_directory.name,
            "files": model_reference["files"],
        },
        "evaluation": {
            "control_samples": int(control_scores.size),
            "normal_flagged": int(normal_flags.sum()),
            "shifted_flagged": int(shifted_flags.sum()),
            "synthetic_shift": [4.0] * len(feature_names),
        },
        "test_evaluated": False,
    }
    if report.get("split_group_column") is not None:
        record["split_group_column"] = report["split_group_column"]

    (directory / "policy.json").write_text(
        json.dumps(record, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    restored = MahalanobisDetector.load(directory / "detector.json")
    probe = np.array([[0.0] * len(feature_names), [8.0] * len(feature_names)])

    original_scores = detector.score_samples(probe)
    restored_scores = restored.score_samples(probe)

    assert isinstance(original_scores, np.ndarray)
    assert isinstance(restored_scores, np.ndarray)
    np.testing.assert_array_equal(original_scores, restored_scores)

    manifest = build_manifest(
        directory,
        ["detector.json", "policy.json"],
    )
    (directory / "integrity_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )

    print("Model ve veri kökeni: EŞLEŞTİ")
    print("Bağlanan model:", run_directory.name)
    print("OOD eğitim kaydı:", detector.n_samples_seen_)
    print(f"Kareli uzaklık eşiği: {policy.threshold:.4f}")
    print(f"Normal kontrol işaretleme: %{100 * normal_flags.mean():.2f}")
    print(f"Kaydırılmış kontrol işaretleme: %{100 * shifted_flags.mean():.2f}")
    print("Kaydetme / yükleme eşleşmesi: BAŞARILI")
    print("Bağlı OOD paket klasörü:", directory)
    print("Son test bölümü kullanılmadı.")
    return directory


if __name__ == "__main__":
    main()
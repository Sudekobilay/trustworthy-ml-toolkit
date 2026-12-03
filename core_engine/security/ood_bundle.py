"""Modelle eşleştirilmiş OOD paketini doğrulayarak yükleme."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from core_engine.security.integrity import IntegrityError, verify_manifest
from core_engine.security.ood import MahalanobisDetector
from core_engine.security.ood_threshold import QuantileOODThreshold

MODEL_FILES = ["model_state.pt", "preprocessing.json", "report.json"]
OOD_FILES = ["detector.json", "policy.json"]


@dataclass(frozen=True)
class LoadedOOD:
    """Birlikte kullanılacak OOD istatistikleri ve eşik."""

    detector: MahalanobisDetector
    policy: QuantileOODThreshold
    feature_names: tuple[str, ...]
    # Doğrulanmış manifestin SHA-256 özeti: paketin değişmez kimliği.
    # Manifest dosya hash'lerini içerdiği için eşik veya detector
    # değişirse bu özet de değişir.
    bundle_sha256: str


def _read_json(path: Path) -> object:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def load_bound_ood(
    ood_directory: str | Path,
    model_directory: str | Path,
) -> LoadedOOD:
    """Dosyaları ve model bağlantısını doğrulayarak OOD paketini yükle.

    Manifestler güvenilir referans kabul edilir.
    Dosyalar kontrol ve kullanım sırasında değiştirilmemelidir.
    Model ağırlıklarını belleğe yüklemez.
    """
    ood_root = Path(ood_directory).resolve()
    model_root = Path(model_directory).resolve()

    # Manifest bir kez okunur; doğrulanan ve kimliği hesaplanan aynı içeriktir.
    ood_manifest_bytes = (ood_root / "integrity_manifest.json").read_bytes()
    verify_manifest(
        ood_root,
        json.loads(ood_manifest_bytes.decode("utf-8")),
        expected_files=OOD_FILES,
    )
    verify_manifest(
        model_root,
        _read_json(model_root / "integrity_manifest.json"),
        expected_files=MODEL_FILES,
    )

    record = _read_json(ood_root / "policy.json")
    report = _read_json(model_root / "report.json")

    if not isinstance(record, dict) or not isinstance(report, dict):
        raise ValueError("OOD politikası ve model raporu nesne olmalıdır.")

    if (
        type(record.get("format_version")) is not int
        or record["format_version"] != 1
        or record.get("input_space") != "raw_numerical"
        or record.get("score_type") != "squared_mahalanobis"
        or record.get("comparison") != "strictly_greater"
        # Must match the run's split (group split for schema runs).
        or record.get("split_algorithm")
        != report.get("split_algorithm", "record-split-v1")
        or record.get("split_group_column") != report.get("split_group_column")
    ):
        raise ValueError("Desteklenmeyen OOD politikası.")

    binding = record.get("model_binding")

    if (
        not isinstance(binding, dict)
        or binding.get("artifact_id") != model_root.name
    ):
        raise IntegrityError("OOD paketinin model kimliği eşleşmiyor.")

    # Mevcut model, OOD hazırlanırken kullanılan dosyalarla aynı olmalı.
    verify_manifest(
        model_root,
        {
            "format_version": 1,
            "algorithm": "sha256",
            "files": binding.get("files"),
        },
        expected_files=MODEL_FILES,
    )

    feature_names = record.get("feature_names")

    if (
        not isinstance(feature_names, list)
        or not feature_names
        or any(
            not isinstance(name, str) or not name.strip()
            for name in feature_names
        )
        or len(set(feature_names)) != len(feature_names)
        or feature_names != report.get("feature_names")
    ):
        raise ValueError("OOD ve model özellik sırası eşleşmiyor.")

    provenance = report.get("preprocessing_provenance")

    if not isinstance(provenance, dict):
        raise ValueError("Modelin veri kökeni bilgisi eksik.")

    source = provenance.get("source")

    if (
        not isinstance(source, dict)
        or not isinstance(record.get("source_sha256"), str)
        or record["source_sha256"] != source.get("sha256")
    ):
        raise IntegrityError("OOD ve modelin kaynak veri özetleri eşleşmiyor.")

    if (
        record.get("split_config") != report.get("split_config")
        # Schema-trained runs keep split_config only at report level.
        or record.get("split_config")
        != provenance.get("split_config", report.get("split_config"))
    ):
        raise ValueError("OOD ve modelin veri ayrımları eşleşmiyor.")

    threshold_data = record.get("threshold_policy")

    if not isinstance(threshold_data, dict) or set(threshold_data) != {
        "threshold",
        "target_tail_fraction",
        "calibration_samples",
    }:
        raise ValueError("Eşik politikası alanları geçersiz.")

    threshold = threshold_data["threshold"]
    fraction = threshold_data["target_tail_fraction"]
    samples = threshold_data["calibration_samples"]

    if (
        type(threshold) not in (int, float)
        or not math.isfinite(threshold)
        or threshold < 0
    ):
        raise ValueError("Eşik sonlu ve negatif olmayan sayı olmalıdır.")

    if (
        type(fraction) not in (int, float)
        or not math.isfinite(fraction)
        or not 0 < fraction < 1
    ):
        raise ValueError("Üst kuyruk oranı geçersiz.")

    if type(samples) is not int or samples <= 0:
        raise ValueError("Eşik ayarlama kayıt sayısı geçersiz.")

    detector = MahalanobisDetector.load(ood_root / "detector.json")

    # Boyut kontrolü: isim sayısı ile detector giriş boyutu eşleşmeli.
    

    detector.score_samples(
        np.zeros((1, len(feature_names)), dtype=np.float64)
    )

    training_samples = record.get("training_samples")

    if (
        type(training_samples) is not int
        or training_samples != detector.n_samples_seen_
        or training_samples != provenance.get("training_samples")
    ):
        raise ValueError("OOD eğitim kayıt sayıları eşleşmiyor.")

    return LoadedOOD(
        detector=detector,
        policy=QuantileOODThreshold(
            threshold=float(threshold),
            target_tail_fraction=float(fraction),
            calibration_samples=samples,
        ),
        feature_names=tuple(feature_names),
        bundle_sha256=hashlib.sha256(ood_manifest_bytes).hexdigest(),
    )
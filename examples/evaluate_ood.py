"""OOD eşiğini ayarla ve ayrı doğrulama kayıtlarında değerlendir."""

import json
import tempfile
from dataclasses import asdict
from pathlib import Path

import numpy as np

from core_engine.data_pipeline.dataset import SyntheticParquetDataset
from core_engine.data_pipeline.splitting import SplitConfig
from core_engine.security.integrity import build_manifest
from core_engine.security.ood import MahalanobisDetector
from core_engine.security.ood_threshold import QuantileOODThreshold


def main() -> None:
    config = SplitConfig(seed=42)

    training = SyntheticParquetDataset(
        "data/synthetic_v1.parquet",
        split="train",
        split_config=config,
    )
    detector = MahalanobisDetector().fit(
        batch["numerical"].numpy() for batch in training
    )

    validation = SyntheticParquetDataset(
        "data/synthetic_v1.parquet",
        split="validation",
        split_config=config,
    )

    calibration_parts: list[np.ndarray] = []
    control_parts: list[np.ndarray] = []
    shifted_parts: list[np.ndarray] = []

    for batch in validation:
        record_ids = batch["record_id"].numpy()
        features = batch["numerical"].numpy().astype(np.float64)
        scores = detector.score_samples(features)

        # Kayıt kimliği paritesiyle tekrarlanabilir, ayrık iki grup.
        calibration_mask = record_ids % 2 == 0
        control_mask = ~calibration_mask

        calibration_parts.append(scores[calibration_mask])
        control_parts.append(scores[control_mask])

        # Kontrollü dağılım değişikliği:
        # yalnızca kontrol grubundaki iki sayısal özelliğe +4 ekle.
        if control_mask.any():
            shifted_parts.append(
                detector.score_samples(features[control_mask] + 4.0)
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

    print("Öğrenilen eğitim kaydı:", detector.n_samples_seen_)
    print("Eşik ayarlama kaydı:", policy.calibration_samples)
    print("Ayrı kontrol kaydı:", control_scores.size)
    print(f"Kareli uzaklık eşiği: {policy.threshold:.4f}")
    print(
        "Normal kontrol grubunda işaretlenen: "
        f"{normal_flags.sum()} / {normal_flags.size} "
        f"(%{100 * normal_flags.mean():.2f})"
    )
    print(
        "+4 kaydırılmış kontrol grubunda işaretlenen: "
        f"{shifted_flags.sum()} / {shifted_flags.size} "
        f"(%{100 * shifted_flags.mean():.2f})"
    )
    print("\nBu sonuç yalnızca uygulanan sentetik kayma senaryosuna aittir.")
    print("API'de otomatik engelleme henüz uygulanmıyor.")
    print("Son test bölümü kullanılmadı.")

    root = Path("artifacts/ood")
    root.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="mahalanobis_", dir=root))

    detector.save(directory / "detector.json")

    policy_record = {
        "format_version": 1,
        "feature_names": ["feature_1", "feature_2"],
        "score_type": "squared_mahalanobis",
        "comparison": "strictly_greater",
        "threshold_policy": asdict(policy),
        "split_config": asdict(config),
        "calibration_selection": "validation_record_id_even",
        "control_selection": "validation_record_id_odd",
        "control_samples": int(control_scores.size),
        "normal_flagged": int(normal_flags.sum()),
        "shifted_flagged": int(shifted_flags.sum()),
        "synthetic_shift": [4.0, 4.0],
        "test_evaluated": False,
    }

    (directory / "policy.json").write_text(
        json.dumps(
            policy_record,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        ) + "\n",
        encoding="utf-8",
    )

    restored = MahalanobisDetector.load(directory / "detector.json")
    probe = np.array([[0.0, 0.0], [8.0, 8.0]])

    np.testing.assert_array_equal(
        detector.score_samples(probe),
        restored.score_samples(probe),
    )

    manifest = build_manifest(
        directory,
        ["detector.json", "policy.json"],
    )
    (directory / "integrity_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\nOOD paket klasörü:", directory)
    print("Kaydetme / yükleme uzaklık eşleşmesi: BAŞARILI")

if __name__ == "__main__":
    main()
"""Veri kökeni kayıtlı ön işleme paketi oluştur."""

import json

from core_engine.data_pipeline.splitting import SplitConfig
from core_engine.features.preprocessing_bundle import fit_preprocessing_bundle


def main() -> None:
    directory = fit_preprocessing_bundle(
        data_path="data/synthetic_v1.parquet",
        output_root="artifacts/preprocessing_bundles",
        split_config=SplitConfig(seed=42),
        batch_size=1024,
    )

    provenance = json.loads(
        (directory / "provenance.json").read_text(encoding="utf-8")
    )

    print("Paket klasörü:", directory)
    print("Kaynak kayıt sayısı:", provenance["source"]["rows"])
    print("Eğitim kayıt sayısı:", provenance["training_samples"])
    print("Fit edilen bölüm:", provenance["fit_split"])
    print("Ayrım algoritması:", provenance["split_algorithm"])
    print("Veri SHA-256:", provenance["source"]["sha256"])
    print("Özellikler:", provenance["feature_names"])


if __name__ == "__main__":
    main()
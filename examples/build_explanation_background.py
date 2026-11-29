"""Modele bağlı açıklama arka planı paketi oluştur.

Train bölümünden sabit tohumla küçük bir örnek seçilir ve API'nin Shapley
açıklamalarında kullanması için kaydedilir. Test bölümü kullanılmaz.
Mevcut model dosyaları değiştirilmez.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from dataclasses import asdict
from pathlib import Path

import numpy as np

from core_engine.data_pipeline.dataset import SyntheticParquetDataset
from core_engine.data_pipeline.splitting import SplitConfig
from core_engine.ml_engine.artifacts import load_verified_artifacts
from core_engine.ml_engine.explain_bundle import (
    BACKGROUND_FILES,
    MODEL_FILES,
    load_bound_background,
)
from core_engine.security.integrity import (
    IntegrityError,
    build_manifest,
    sha256_file,
    verify_manifest,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--size", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_directory = args.run_dir.resolve()
    report = load_verified_artifacts(run_directory).report

    source = report["preprocessing_provenance"]["source"]
    data_path = Path(report["data_path"]).resolve()
    source_hash = sha256_file(data_path)
    if source_hash != source["sha256"]:
        raise IntegrityError("Veri dosyası modelin eğitim kaynağıyla eşleşmiyor.")

    model_reference = build_manifest(run_directory, MODEL_FILES)
    config = SplitConfig(**report["split_config"])

    numerical_parts, category_parts = [], []
    for batch in SyntheticParquetDataset(data_path, split="train", split_config=config):
        numerical_parts.append(batch["numerical"].numpy().astype(np.float64))
        category_parts.append(batch["categorical"].numpy()[:, 0].astype(np.int64))

    numerical = np.concatenate(numerical_parts)
    categories = np.concatenate(category_parts)

    rng = np.random.default_rng(args.seed)
    chosen = np.sort(rng.choice(len(numerical), size=args.size, replace=False))

    verify_manifest(run_directory, model_reference, expected_files=MODEL_FILES)

    root = Path("artifacts/explain")
    root.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="bound_", dir=root))

    record = {
        "format_version": 1,
        "method": "exact_shapley_interventional",
        "output_space": "probability",
        "feature_names": report["feature_names"],
        "category_name": "category_id",
        "numerical": numerical[chosen].tolist(),
        "categories": categories[chosen].tolist(),
        "selection": {"split": "train", "seed": args.seed, "size": args.size},
        "split_config": asdict(config),
        "source_sha256": source_hash,
        "model_binding": {
            "artifact_id": run_directory.name,
            "files": model_reference["files"],
        },
        "test_evaluated": False,
    }
    (directory / "background.json").write_text(
        json.dumps(record, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    (directory / "integrity_manifest.json").write_text(
        json.dumps(build_manifest(directory, BACKGROUND_FILES), indent=2) + "\n",
        encoding="utf-8",
    )

    loaded = load_bound_background(directory, run_directory)

    print("Bağlanan model:", run_directory.name)
    print("Arka plan kaydı:", len(loaded.numerical), "(train, seed", args.seed, ")")
    print("Paket kimliği:", loaded.bundle_sha256)
    print("Açıklama arka plan klasörü:", directory)
    print("Son test bölümü kullanılmadı.")


if __name__ == "__main__":
    main()

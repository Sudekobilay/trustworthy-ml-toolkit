"""Modele bağlı açıklama arka planı paketi oluştur.

Train bölümünden sabit tohumla küçük bir örnek seçilir ve API'nin Shapley
açıklamalarında kullanması için kaydedilir. Test bölümü kullanılmaz.
Mevcut model dosyaları değiştirilmez.

Schema-trained runs (e.g. Adult) are supported: the train split honours the
run's group split, and the bundle (format 2) stores every categorical column
so /explain attributes over the original features.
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
from core_engine.ml_engine.explain_bundle import (
    BACKGROUND_FILES,
    MODEL_FILES,
    load_bound_background,
)
from core_engine.ml_engine.run_outputs import split_dataset
from core_engine.security.integrity import (
    IntegrityError,
    build_manifest,
    sha256_file,
    verify_manifest,
)


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--size", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-root", type=Path, default=Path("artifacts/explain"))
    args = parser.parse_args(argv)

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
    for batch in split_dataset(report, "train"):
        numerical_parts.append(batch["numerical"].numpy().astype(np.float64))
        category_parts.append(batch["categorical"].numpy().astype(np.int64))

    numerical = np.concatenate(numerical_parts)
    categories = np.concatenate(category_parts)

    rng = np.random.default_rng(args.seed)
    size = min(args.size, len(numerical))
    chosen = np.sort(rng.choice(len(numerical), size=size, replace=False))

    verify_manifest(run_directory, model_reference, expected_files=MODEL_FILES)

    root = args.out_root
    root.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="bound_", dir=root))

    schema_run = "dataset_schema" in report
    record = {
        "format_version": 2 if schema_run else 1,
        "method": "shapley_interventional",
        "output_space": "probability",
        "feature_names": report["feature_names"],
        "numerical": numerical[chosen].tolist(),
    }
    if schema_run:
        record["category_names"] = report["categorical_feature_names"]
        record["categorical"] = categories[chosen].tolist()
    else:
        record["method"] = "exact_shapley_interventional"
        record["category_name"] = "category_id"
        record["categories"] = categories[chosen][:, 0].tolist()
    record |= {
        "selection": {"split": "train", "seed": args.seed, "size": size},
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
    return directory


if __name__ == "__main__":
    main()

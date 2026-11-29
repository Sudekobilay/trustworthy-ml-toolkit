"""Ön işleme paketinin veri ve ayrım bilgileriyle doğrulanması."""

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

from core_engine.data_pipeline.parquet_builder import (
    BuilderConfig,
    build_parquet,
)
from core_engine.data_pipeline.splitting import RecordSplitter, SplitConfig
from core_engine.features.preprocessing_bundle import (
    fit_preprocessing_bundle,
    load_preprocessing_bundle,
)
from core_engine.features.standardization import StreamingStandardizer
from core_engine.security.integrity import IntegrityError, sha256_file, verify_manifest


def test_bundle_records_source_and_training_only_statistics(
    tmp_path: Path,
) -> None:
    source = tmp_path / "data.parquet"
    build_parquet(BuilderConfig(source, rows=101, batch_size=20))

    config = SplitConfig(seed=17)
    directory = fit_preprocessing_bundle(
        source,
        tmp_path / "bundles",
        split_config=config,
        batch_size=13,
    )

    provenance = json.loads(
        (directory / "provenance.json").read_text(encoding="utf-8")
    )
    manifest = json.loads(
        (directory / "integrity_manifest.json").read_text(encoding="utf-8")
    )

    verify_manifest(
        directory,
        manifest,
        expected_files=["standardizer.json", "provenance.json"],
    )

    assert provenance["source"]["sha256"] == sha256_file(source)
    assert provenance["source"]["rows"] == 101
    assert provenance["split_config"] == asdict(config)
    assert provenance["fit_split"] == "train"

    # Beklenen istatistikleri dosyadan bağımsız bir hesapla bul.
    table = pq.read_table(source)
    splitter = RecordSplitter(config)
    mask = np.array(
        [
            splitter.assign(record_id) == "train"
            for record_id in table["record_id"].to_pylist()
        ]
    )
    values = np.column_stack(
        [
            table["feature_1"].to_numpy(),
            table["feature_2"].to_numpy(),
        ]
    ).astype(np.float64)

    scaler = StreamingStandardizer.load(
        directory / "standardizer.json",
        expected_feature_names=["feature_1", "feature_2"],
    )

    assert scaler.n_samples_seen_ == int(mask.sum())
    assert provenance["training_samples"] == int(mask.sum())
    np.testing.assert_allclose(
        scaler.mean_,
        values[mask].mean(axis=0),
        atol=1e-12,
    )
    np.testing.assert_allclose(
        scaler.scale_,
        values[mask].std(axis=0),
        atol=1e-12,
    )


def test_repeated_runs_create_separate_bundles(tmp_path: Path) -> None:
    source = tmp_path / "data.parquet"
    build_parquet(BuilderConfig(source, rows=101))

    first = fit_preprocessing_bundle(source, tmp_path / "bundles")
    original_bytes = (first / "standardizer.json").read_bytes()

    second = fit_preprocessing_bundle(source, tmp_path / "bundles")

    assert first != second
    assert (first / "standardizer.json").read_bytes() == original_bytes
    assert (second / "standardizer.json").read_bytes() == original_bytes

def test_matching_bundle_can_be_loaded(tmp_path: Path) -> None:
    source = tmp_path / "data.parquet"
    build_parquet(BuilderConfig(source, rows=101))
    config = SplitConfig(seed=42)

    directory = fit_preprocessing_bundle(
        source,
        tmp_path / "bundles",
        split_config=config,
    )

    scaler = load_preprocessing_bundle(directory, source, config)

    assert scaler.n_samples_seen_ > 0
    assert scaler.mean_.shape == (2,)


def test_changed_source_is_rejected(tmp_path: Path) -> None:
    source = tmp_path / "data.parquet"
    build_parquet(BuilderConfig(source, rows=101))

    directory = fit_preprocessing_bundle(source, tmp_path / "bundles")

    # Geçerli ama farklı bir veri dosyası kullanmayı dene.
    other_source = tmp_path / "other.parquet"
    build_parquet(BuilderConfig(other_source, rows=101, seed=99))

    with pytest.raises(IntegrityError, match="kaynağıyla"):
        load_preprocessing_bundle(directory, other_source, SplitConfig())


def test_changed_split_settings_are_rejected(tmp_path: Path) -> None:
    source = tmp_path / "data.parquet"
    build_parquet(BuilderConfig(source, rows=101))

    directory = fit_preprocessing_bundle(
        source,
        tmp_path / "bundles",
        split_config=SplitConfig(seed=42),
    )

    with pytest.raises(ValueError, match="ayrımı ayarları"):
        load_preprocessing_bundle(
            directory,
            source,
            SplitConfig(seed=99),
        )
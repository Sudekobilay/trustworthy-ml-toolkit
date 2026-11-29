"""Model ve OOD paketi testlerinin ortak yardımcıları."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from core_engine.data_pipeline.splitting import SplitConfig
from core_engine.features.standardization import StreamingStandardizer
from core_engine.ml_engine.models import TabularMLP
from core_engine.security.integrity import build_manifest
from core_engine.security.ood import MahalanobisDetector


def build_saved_run(tmp_path: Path) -> Path:
    """Gerçek deneyden bağımsız, küçük bir model paketini klasöre yaz."""
    torch.manual_seed(42)

    config = {
        "numerical_features": 2,
        "categorical_cardinalities": [4],
        "embedding_dims": [3],
        "hidden_dims": [8],
    }

    model = TabularMLP(**config)
    torch.save(model.state_dict(), tmp_path / "model_state.pt")

    scaler = StreamingStandardizer().fit(
        [np.array([[1.0, 2.0], [3.0, 4.0]])]
    )
    scaler.save(
        tmp_path / "preprocessing.json",
        feature_names=["feature_1", "feature_2"],
    )

    report = {
        "format_version": 1,
        "status": "completed",
        "model_type": "TabularMLP",
        "model_config": config,
        "feature_names": ["feature_1", "feature_2"],
        "artifacts": {
            "weights": "model_state.pt",
            "preprocessing": "preprocessing.json",
        },
    }

    (tmp_path / "report.json").write_text(
        json.dumps(report),
        encoding="utf-8",
    )

    return tmp_path



def update_report(directory: Path, field: str, value: object) -> None:
    """Bir rapor alanını test senaryosu için değiştir."""
    path = directory / "report.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    report[field] = value
    path.write_text(json.dumps(report), encoding="utf-8")



def write_manifest(directory: Path) -> None:
    """Test dosyalarının mevcut durumunu referans al."""
    manifest = build_manifest(
        directory,
        ["model_state.pt", "preprocessing.json", "report.json"],
    )
    (directory / "integrity_manifest.json").write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )



def prepare_bound_ood(saved_run: Path) -> Path:
    """Küçük model fixture'ı için modelle eşleşen OOD paketi oluştur."""
    split_config = asdict(SplitConfig())
    source_hash = "a" * 64

    update_report(saved_run, "split_config", split_config)
    update_report(
        saved_run,
        "preprocessing_provenance",
        {
            "source": {"sha256": source_hash},
            "split_config": split_config,
            "training_samples": 4,
        },
    )
    write_manifest(saved_run)

    directory = saved_run / "ood"
    directory.mkdir()

    detector = MahalanobisDetector().fit(
        [
            np.array(
                [
                    [-1.0, -1.0],
                    [-1.0, 1.0],
                    [1.0, -1.0],
                    [1.0, 1.0],
                ]
            )
        ]
    )
    detector.save(directory / "detector.json")

    model_manifest = build_manifest(
        saved_run,
        ["model_state.pt", "preprocessing.json", "report.json"],
    )

    policy = {
        "format_version": 1,
        "feature_names": ["feature_1", "feature_2"],
        "input_space": "raw_numerical",
        "score_type": "squared_mahalanobis",
        "comparison": "strictly_greater",
        "split_algorithm": "record-split-v1",
        "split_config": split_config,
        "source_sha256": source_hash,
        "training_samples": 4,
        "model_binding": {
            "artifact_id": saved_run.name,
            "files": model_manifest["files"],
        },
        "threshold_policy": {
            "threshold": 9.0,
            "target_tail_fraction": 0.01,
            "calibration_samples": 100,
        },
    }
    (directory / "policy.json").write_text(
        json.dumps(policy),
        encoding="utf-8",
    )
    write_ood_manifest(directory)
    return directory


def write_ood_manifest(directory: Path) -> None:
    manifest = build_manifest(
        directory,
        ["detector.json", "policy.json"],
    )
    (directory / "integrity_manifest.json").write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )


def prepare_bound_background(saved_run: Path) -> Path:
    """Küçük model fixture'ı için modelle eşleşen açıklama arka planı."""
    write_manifest(saved_run)
    directory = saved_run / "explain"
    directory.mkdir()

    model_manifest = build_manifest(
        saved_run,
        ["model_state.pt", "preprocessing.json", "report.json"],
    )
    record = {
        "format_version": 1,
        "method": "exact_shapley_interventional",
        "output_space": "probability",
        "feature_names": ["feature_1", "feature_2"],
        "category_name": "category_id",
        "numerical": [[1.0, 2.0], [3.0, 4.0], [2.0, 3.0]],
        "categories": [0, 1, 2],
        "selection": {"split": "train", "seed": 0, "size": 3},
        "model_binding": {
            "artifact_id": saved_run.name,
            "files": model_manifest["files"],
        },
        "test_evaluated": False,
    }
    (directory / "background.json").write_text(json.dumps(record), encoding="utf-8")
    write_background_manifest(directory)
    return directory


def write_background_manifest(directory: Path) -> None:
    manifest = build_manifest(directory, ["background.json"])
    (directory / "integrity_manifest.json").write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )

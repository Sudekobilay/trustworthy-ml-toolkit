"""Robustness experiments for a saved run (synthetic or schema-trained).

Applies Gaussian noise, missingness (train-mean imputation) and covariate
shift to the raw numeric features of one split and writes metric deltas vs.
clean data to ``<out-root>/<run>/robustness_report.json`` (never overwritten).

  python examples/robustness_report.py --run-dir artifacts/runs/<id> --seed 0
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from core_engine.data_pipeline.dataset import SyntheticParquetDataset
from core_engine.data_pipeline.ingested_dataset import IngestedParquetDataset
from core_engine.data_pipeline.splitting import SplitConfig
from core_engine.ml_engine.artifacts import load_verified_artifacts
from core_engine.ml_engine.registry import manifest_sha256
from core_engine.ml_engine.robustness import run_robustness, torch_predictor
from core_engine.security.integrity import IntegrityError, sha256_file

REPORT_NAME = "robustness_report.json"


def _split_arrays(report: dict, split: str):
    data_path = Path(report["data_path"]).resolve()
    expected = report["preprocessing_provenance"]["source"]["sha256"]
    if sha256_file(data_path) != expected:
        raise IntegrityError("Data file does not match the model's training source.")
    split_config = SplitConfig(**report["split_config"])
    if "dataset_schema" in report:
        dataset = IngestedParquetDataset(
            data_path.parent, split=split, split_config=split_config
        )
    else:
        dataset = SyntheticParquetDataset(
            data_path, split=split, split_config=split_config
        )
    numerical, categorical, targets = [], [], []
    for batch in dataset:
        numerical.append(batch["numerical"].numpy().astype(np.float64))
        categorical.append(batch["categorical"].numpy().astype(np.int64))
        targets.append(batch["target"].numpy().reshape(-1).astype(np.int64))
    if not numerical:
        raise ValueError(f"Split '{split}' is empty.")
    return np.vstack(numerical), np.vstack(categorical), np.concatenate(targets)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-root", type=Path, default=Path("artifacts/reports"))
    args = parser.parse_args(argv)

    run_dir = args.run_dir.resolve()
    loaded = load_verified_artifacts(run_dir)
    loaded.model.eval()
    numerical, categorical, targets = _split_arrays(loaded.report, args.split)
    result = run_robustness(
        torch_predictor(loaded.model, loaded.scaler),
        numerical,
        categorical,
        targets,
        loaded.scaler.mean_,
        loaded.scaler.scale_,
        feature_names=loaded.report["feature_names"],
        seed=args.seed,
    )
    path = args.out_root / run_dir.name / REPORT_NAME
    if path.exists():
        raise FileExistsError(f"Report already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "model_sha256": manifest_sha256(run_dir),
        "split": args.split,
        **result,
    }
    path.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")

    def fmt(value: float | None) -> str:
        return "   -   " if value is None else f"{value:+.4f}"

    clean = result["clean"]
    print(f"clean: roc_auc={clean['roc_auc']} brier={clean['brier']:.4f}")
    print("kind              params                         d_roc_auc  d_brier")
    for item in result["experiments"]:
        params = ",".join(f"{k}={v}" for k, v in item["params"].items())
        delta = item["delta"]
        print(f"{item['kind']:17s} {params:30s} {fmt(delta['roc_auc'])}  "
              f"{fmt(delta['brier'])}")
    print(f"Written: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

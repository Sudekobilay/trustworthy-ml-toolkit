"""Train a TabularMLP on an ingested dataset directory.

    python examples/train_from_dataset.py --dataset data/adult_ingested \
        --runs-root artifacts/runs --epochs 10

The dataset directory comes from ``examples/ingest_dataset.py``; all its
hashes are verified first. The DatasetSchema (and its SHA-256) is bound into
the run's ``report.json``, which ``integrity_manifest.json`` covers. Serve
the printed run directory with ``ML_RUN_DIR``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from core_engine.ml_engine.schema_training import TrainingConfig, train_from_dataset


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--runs-root", type=Path, default=Path("artifacts/runs"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--group-column",
        default=None,
        help="Optional: split by this column so no group spans splits.",
    )
    args = parser.parse_args(argv)

    run_directory = train_from_dataset(
        args.dataset,
        args.runs_root,
        TrainingConfig(
            seed=args.seed,
            epochs=args.epochs,
            learning_rate=args.learning_rate,
            batch_size=args.batch_size,
        ),
        group_column=args.group_column,
    )
    print(f"Run directory: {run_directory}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

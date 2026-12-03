"""Benchmark steps. Each step runs in its own subprocess (see ``run.py``).

``python -m benchmarks.steps STEP --rows N --work DIR --seed S`` prints one
JSON object with wall time, CPU time, peak memory and file sizes.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from collections.abc import Callable
from pathlib import Path

STEPS = (
    "ingest",
    "validate",
    "preprocess",
    "predict",
    "lineage_verify",
    "read_pyarrow",
    "read_pandas",
)
TRAIN_ROWS = 5_000
PREDICT_BATCH = 65_536


# ---------------------------------------------------------------- memory
def peak_rss_bytes() -> tuple[int | None, str]:
    """Peak resident set size of this process and the method used."""
    try:
        import resource  # Unix only

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # Linux reports KiB, macOS bytes.
        return (int(peak) if sys.platform == "darwin" else int(peak) * 1024,
                "resource.getrusage")
    except ImportError:
        pass
    try:
        import psutil  # type: ignore[import-not-found]

        info = psutil.Process().memory_info()
        return int(getattr(info, "peak_wset", info.rss)), "psutil"
    except ImportError:
        return None, "unavailable"


def cpu_seconds() -> float:
    times = os.times()
    return float(times.user + times.system)


def file_size(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


# ---------------------------------------------------------------- setup
def generate_csv(path: Path, rows: int, seed: int, chunk: int = 500_000) -> None:
    """Synthetic CSV matching ``synthetic_schema()`` (setup, not a result)."""
    import numpy as np

    rng = np.random.default_rng(seed)
    tmp = path.with_suffix(".partial")
    with tmp.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write("record_id,feature_1,feature_2,category_id,target\n")
        for start in range(0, rows, chunk):
            n = min(chunk, rows - start)
            ids = np.arange(start, start + n)
            f1 = rng.normal(size=n)
            f2 = rng.normal(2.0, 3.0, size=n)
            cat = rng.integers(0, 4, size=n)
            target = (f1 + 0.3 * f2 + rng.normal(scale=0.5, size=n) > 0.6).astype(int)
            data = np.column_stack([ids, f1, f2, cat, target])
            np.savetxt(handle, data, fmt=["%d", "%.6f", "%.6f", "%d", "%d"],
                       delimiter=",")
    tmp.replace(path)


def paths(work: Path, rows: int) -> dict[str, Path]:
    base = work / f"rows_{rows}"
    return {
        "base": base,
        "csv": base / "data.csv",
        "ingested": base / "ingested",
        "model": work / "model_run",
    }


def prepare(work: Path, rows: int, seed: int) -> None:
    """Create the CSV, ingested dataset and small model if missing."""
    from core_engine.data_pipeline.ingest import ingest_csv
    from core_engine.data_pipeline.schema import synthetic_schema

    p = paths(work, rows)
    p["base"].mkdir(parents=True, exist_ok=True)
    if not p["csv"].is_file():
        generate_csv(p["csv"], rows, seed)
    if not p["ingested"].is_dir():
        ingest_csv(p["csv"], synthetic_schema(), p["ingested"])
    if not p["model"].is_dir():
        from core_engine.ml_engine.schema_training import (
            TrainingConfig,
            train_from_dataset,
        )

        small = paths(work, TRAIN_ROWS)
        small["base"].mkdir(parents=True, exist_ok=True)
        if not small["csv"].is_file():
            generate_csv(small["csv"], TRAIN_ROWS, seed)
        if not small["ingested"].is_dir():
            ingest_csv(small["csv"], synthetic_schema(), small["ingested"])
        runs = work / "model_runs"
        run = train_from_dataset(
            small["ingested"], runs, TrainingConfig(epochs=2, seed=seed)
        )
        run.rename(p["model"])


# ---------------------------------------------------------------- steps
def _ingest(p: dict[str, Path], seed: int) -> dict[str, object]:
    from core_engine.data_pipeline.ingest import ingest_csv
    from core_engine.data_pipeline.schema import synthetic_schema

    out = p["base"] / f"ingest_out_{os.getpid()}"
    try:
        manifest = ingest_csv(p["csv"], synthetic_schema(), out)
        size = file_size(out)
    finally:
        shutil.rmtree(out, ignore_errors=True)
    return {"input_bytes": file_size(p["csv"]), "output_bytes": size,
            "rows_out": manifest["rows"]}


def _validate(p: dict[str, Path], seed: int) -> dict[str, object]:
    from core_engine.data_pipeline.ingest import verify_dataset

    manifest = verify_dataset(p["ingested"])
    return {"input_bytes": file_size(p["ingested"]), "rows_out": manifest["rows"]}


def _preprocess(p: dict[str, Path], seed: int) -> dict[str, object]:
    from core_engine.data_pipeline.ingested_dataset import IngestedParquetDataset
    from core_engine.features.standardization import StreamingStandardizer

    ds = IngestedParquetDataset(p["ingested"], batch_size=PREDICT_BATCH)
    scaler = StreamingStandardizer().fit(b["numerical"].numpy() for b in ds)
    rows = 0
    for batch in ds:
        rows += scaler.transform(batch["numerical"].numpy()).shape[0]
    return {"input_bytes": file_size(p["ingested"]), "rows_out": rows}


def _predict(p: dict[str, Path], seed: int) -> dict[str, object]:
    import numpy as np
    import pyarrow.parquet as pq

    from core_engine.ml_engine.prediction import TabularPredictor

    predictor = TabularPredictor(p["model"])
    names = ["feature_1", "feature_2"]
    rows = 0
    checksum = 0.0
    parquet = next(p["ingested"].glob("*.parquet"))
    with pq.ParquetFile(parquet) as handle:
        for batch in handle.iter_batches(
            batch_size=PREDICT_BATCH, columns=[*names, "category_id"]
        ):
            num = np.column_stack(
                [batch.column(n).to_numpy() for n in names]
            ).astype(np.float64)
            cat = batch.column("category_id").to_numpy().astype(np.int64)[:, None]
            proba = predictor.predict_proba(num, cat, names)
            rows += proba.shape[0]
            checksum += float(proba.sum())
    return {"input_bytes": file_size(parquet), "rows_out": rows,
            "batch_size": PREDICT_BATCH, "mean_probability": checksum / rows}


def _lineage_verify(p: dict[str, Path], seed: int) -> dict[str, object]:
    """Dominant cost of ``lineage verify``: dataset hash + split recompute."""
    from dataclasses import asdict

    from core_engine.data_pipeline.ingest import MANIFEST_FILE
    from core_engine.data_pipeline.splitting import SplitConfig
    from core_engine.ml_engine.lineage import _recompute_split
    from core_engine.security.integrity import sha256_file

    root = p["ingested"]
    manifest = json.loads((root / MANIFEST_FILE).read_text(encoding="utf-8"))
    parquet = root / manifest["parquet_file"]
    if sha256_file(parquet) != manifest["parquet_sha256"]:
        raise RuntimeError("parquet hash mismatch")
    report = {"split_config": asdict(SplitConfig(seed=seed)),
              "training_config": {"batch_size": 1024}}
    splits = _recompute_split(report, {"kind": "ingested"}, root)
    return {"input_bytes": file_size(parquet),
            "rows_out": sum(int(s["count"]) for s in splits.values())}


def _read_pyarrow(p: dict[str, Path], seed: int) -> dict[str, object]:
    import pyarrow.csv as pacsv

    table = pacsv.read_csv(p["csv"])
    return {"input_bytes": file_size(p["csv"]), "rows_out": table.num_rows}


def _read_pandas(p: dict[str, Path], seed: int) -> dict[str, object]:
    try:
        import pandas as pd  # type: ignore[import-untyped]
    except ImportError:
        return {"skipped": "pandas not installed"}
    frame = pd.read_csv(p["csv"])
    return {"input_bytes": file_size(p["csv"]), "rows_out": int(len(frame))}


STEP_FUNCTIONS: dict[str, Callable[[dict[str, Path], int], dict[str, object]]] = {
    "ingest": _ingest,
    "validate": _validate,
    "preprocess": _preprocess,
    "predict": _predict,
    "lineage_verify": _lineage_verify,
    "read_pyarrow": _read_pyarrow,
    "read_pandas": _read_pandas,
}


# Modules imported before the clock starts, so import time is not measured.
IMPORTS: dict[str, tuple[str, ...]] = {
    "ingest": ("core_engine.data_pipeline.ingest",),
    "validate": ("core_engine.data_pipeline.ingest",),
    "preprocess": ("core_engine.data_pipeline.ingested_dataset",
                   "core_engine.features.standardization"),
    "predict": ("core_engine.ml_engine.prediction",),
    "lineage_verify": ("core_engine.ml_engine.lineage",
                       "core_engine.data_pipeline.ingested_dataset"),
    "read_pyarrow": ("pyarrow.csv",),
    "read_pandas": (),
}


def run_step(step: str, rows: int, work: Path, seed: int) -> dict[str, object]:
    """Measure one step in the current process (call in a fresh process)."""
    import importlib

    for module in IMPORTS[step]:
        importlib.import_module(module)
    p = paths(work, rows)
    baseline, method = peak_rss_bytes()
    cpu0, t0 = cpu_seconds(), time.perf_counter()
    extra = STEP_FUNCTIONS[step](p, seed)
    wall = time.perf_counter() - t0
    cpu = cpu_seconds() - cpu0
    peak, method = peak_rss_bytes()
    result: dict[str, object] = {
        "step": step, "rows": rows, "wall_s": wall, "cpu_s": cpu,
        "peak_rss_bytes": peak, "rss_before_step_bytes": baseline,
        "memory_method": method,
        "rows_per_s": (rows / wall) if wall > 0 and "skipped" not in extra else None,
    }
    result.update(extra)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=[*STEPS, "prepare"])
    parser.add_argument("--rows", type=int, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if args.step == "prepare":
        t0 = time.perf_counter()
        prepare(args.work, args.rows, args.seed)
        print(json.dumps({"setup_s": time.perf_counter() - t0}))
        return 0
    print(json.dumps(run_step(args.step, args.rows, args.work, args.seed)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

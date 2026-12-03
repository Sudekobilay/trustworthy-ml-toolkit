"""Compare temperature scaling, Platt scaling and isotonic regression.

Fits every method on the VALIDATION split of a saved run, evaluates ECE,
Brier and log-loss on the TEST split and writes
``<out-root>/<run>/calibration_comparison.json`` (never overwritten). The
served calibration bundle is not touched.

  python examples/compare_calibration.py --run-dir artifacts/runs/<id>
"""

from __future__ import annotations

import argparse
from pathlib import Path

from core_engine.ml_engine.artifacts import load_verified_artifacts
from core_engine.ml_engine.calibration_methods import (
    METHODS,
    compare_calibration_methods,
)
from core_engine.ml_engine.registry import manifest_sha256
from core_engine.ml_engine.run_outputs import split_outputs, write_new_json

REPORT_NAME = "calibration_comparison.json"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--bins", type=int, default=10)
    parser.add_argument("--out-root", type=Path, default=Path("artifacts/reports"))
    args = parser.parse_args(argv)

    run_dir = args.run_dir.resolve()
    path = args.out_root / run_dir.name / REPORT_NAME
    if path.exists():
        raise FileExistsError(f"Report already exists: {path}")
    loaded = load_verified_artifacts(run_dir)
    validation = split_outputs(loaded, "validation")
    test = split_outputs(loaded, "test")
    result = compare_calibration_methods(
        validation.logits, validation.targets, test.logits, test.targets, args.bins
    )
    write_new_json(
        path,
        {"schema_version": 1, "model_sha256": manifest_sha256(run_dir), **result},
    )
    print("method               test_ece  test_brier  test_log_loss")
    for name in METHODS:
        m = result["methods"][name]["test"]
        print(f"{name:20s} {m['ece']:.4f}    {m['brier']:.4f}      {m['log_loss']:.4f}")
    print(f"Best (test ECE): {result['best_test_ece']}")
    print(f"Written: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

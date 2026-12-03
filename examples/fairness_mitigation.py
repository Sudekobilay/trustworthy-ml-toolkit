"""Group-specific decision thresholds as fairness post-processing.

Thresholds are fitted on VALIDATION (equal TPR or demographic parity within
a tolerance) and applied to TEST. Writes accuracy, DP gap and EO gap before
and after to ``<out-root>/<run>/fairness_mitigation.json`` (never
overwritten). Group column: a schema column (e.g. ``sex``) for schema runs;
``category_id`` for synthetic runs (not a demographic attribute, demo only).

  python examples/fairness_mitigation.py --run-dir artifacts/runs/<id> \
      --group-column sex --criterion equal_opportunity --tolerance 0.05
"""

from __future__ import annotations

import argparse
from pathlib import Path

from core_engine.ml_engine.artifacts import load_verified_artifacts
from core_engine.ml_engine.calibration import _sigmoid
from core_engine.ml_engine.fairness_mitigation import (
    CRITERIA,
    mitigate_with_group_thresholds,
)
from core_engine.ml_engine.registry import manifest_sha256
from core_engine.ml_engine.run_outputs import split_outputs, write_new_json

REPORT_NAME = "fairness_mitigation.json"


def _fmt(value: float | None) -> str:
    return "-" if value is None else f"{value:.4f}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--group-column", default=None)
    parser.add_argument("--criterion", choices=CRITERIA, default="equal_opportunity")
    parser.add_argument("--tolerance", type=float, default=0.05)
    parser.add_argument("--min-group-size", type=int, default=30)
    parser.add_argument("--out-root", type=Path, default=Path("artifacts/reports"))
    args = parser.parse_args(argv)

    run_dir = args.run_dir.resolve()
    path = args.out_root / run_dir.name / REPORT_NAME
    if path.exists():
        raise FileExistsError(f"Report already exists: {path}")
    loaded = load_verified_artifacts(run_dir)
    group_column = args.group_column
    if group_column is None:
        sensitive = (
            [c.name for c in loaded.schema.sensitive_columns]
            if loaded.schema is not None
            else []
        )
        group_column = sensitive[0] if sensitive else "category_id"
    validation = split_outputs(loaded, "validation", group_column)
    test = split_outputs(loaded, "test", group_column)
    assert validation.groups is not None and test.groups is not None
    result = mitigate_with_group_thresholds(
        _sigmoid(validation.logits), validation.targets, validation.groups,
        _sigmoid(test.logits), test.targets, test.groups,
        criterion=args.criterion,
        tolerance=args.tolerance,
        min_group_size=args.min_group_size,
    )
    write_new_json(
        path,
        {
            "schema_version": 1,
            "model_sha256": manifest_sha256(run_dir),
            "group_column": group_column,
            **result,
        },
    )
    print(f"group: {group_column}  criterion: {args.criterion}")
    print("split       stage   accuracy  dp_gap  eo_gap")
    for split in ("validation", "test"):
        for stage in ("before", "after"):
            m = result[split][stage]
            print(f"{split:11s} {stage:7s} {m['accuracy']:.4f}    "
                  f"{_fmt(m['demographic_parity_gap'])}  "
                  f"{_fmt(m['equal_opportunity_gap'])}")
    print(f"Test within tolerance: {result['test']['within_tolerance']}")
    print(f"Written: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

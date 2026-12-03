"""Compare OOD detectors: existing Mahalanobis (raw), standardized
Mahalanobis and kNN distance, by AUROC of test vs synthetic OOD samples
(shifted / noised copies of the test features, deterministic per seed).

Writes ``<out-root>/<run>/ood_comparison.json`` (never overwritten).

  python examples/compare_ood.py --run-dir artifacts/runs/<id> --seed 0
"""

from __future__ import annotations

import argparse
from pathlib import Path

from core_engine.ml_engine.artifacts import load_verified_artifacts
from core_engine.ml_engine.registry import manifest_sha256
from core_engine.ml_engine.run_outputs import split_outputs, write_new_json
from core_engine.security.ood_methods import METHODS, compare_ood_methods

REPORT_NAME = "ood_comparison.json"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--out-root", type=Path, default=Path("artifacts/reports"))
    args = parser.parse_args(argv)

    run_dir = args.run_dir.resolve()
    path = args.out_root / run_dir.name / REPORT_NAME
    if path.exists():
        raise FileExistsError(f"Report already exists: {path}")
    loaded = load_verified_artifacts(run_dir)
    train = split_outputs(loaded, "train")
    test = split_outputs(loaded, "test")
    result = compare_ood_methods(
        train.numerical,
        test.numerical,
        loaded.scaler.mean_,
        loaded.scaler.scale_,
        seed=args.seed,
        k=args.k,
    )
    write_new_json(
        path,
        {
            "schema_version": 1,
            "model_sha256": manifest_sha256(run_dir),
            "feature_names": loaded.report["feature_names"],
            **result,
        },
    )
    print("kind   params            " + "  ".join(f"{m:>24s}" for m in METHODS))
    for item in result["experiments"]:
        params = ",".join(f"{k}={v}" for k, v in item["params"].items())
        print(f"{item['kind']:6s} {params:17s} "
              + "  ".join(f"{item['auroc'][m]:24.4f}" for m in METHODS))
    print(f"Written: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

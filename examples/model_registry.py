"""Model kayit defteri icin komut satiri araci.

Ornekler:
  python examples/model_registry.py register --run-dir artifacts/runs/<id> --note "..."
  python examples/model_registry.py promote --sha <sha256>   # gated
  python examples/model_registry.py promote --sha <sha> --override-reason "..."
  python examples/model_registry.py rollback --note "..."
  python examples/model_registry.py list
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from core_engine.ml_engine.artifacts import load_verified_artifacts
from core_engine.ml_engine.promotion_gate import PromotionGate
from core_engine.ml_engine.registry import ModelRegistry, RegistryError

DEFAULT_REGISTRY = Path("artifacts/registry/events.jsonl")
DEFAULT_REPORTS = Path("artifacts/reports")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
    commands = parser.add_subparsers(dest="command", required=True)

    register = commands.add_parser("register", help="Dogrulanan modeli kaydet")
    register.add_argument("--run-dir", type=Path, required=True)
    register.add_argument("--note", default="")

    for name in ("promote", "retire"):
        command = commands.add_parser(name)
        command.add_argument("--sha", required=True)
        command.add_argument("--note", default="")
        if name == "promote":
            command.add_argument("--reports-root", type=Path, default=DEFAULT_REPORTS)
            command.add_argument("--min-roc-auc", type=float, default=0.7)
            command.add_argument("--max-ece", type=float, default=0.1)
            command.add_argument("--max-fairness-gap", type=float, default=None)
            command.add_argument("--gate-split", default="test")
            command.add_argument(
                "--override-reason",
                default=None,
                help="Bypass a failed gate; the reason is logged in the event.",
            )

    rollback = commands.add_parser("rollback", help="Onceki aktif modele don")
    rollback.add_argument("--note", default="")

    commands.add_parser("list", help="Kayitli modelleri goster")
    args = parser.parse_args(argv)
    gate = None
    if args.command == "promote":
        gate = PromotionGate(
            reports_root=args.reports_root,
            min_roc_auc=args.min_roc_auc,
            max_ece=args.max_ece,
            max_fairness_gap=args.max_fairness_gap,
            split=args.gate_split,
        )
    # The gate is passed to promote() per call: the same library code path
    # as ModelRegistry(...).promote(sha, gate=PromotionGate(...)).
    registry = ModelRegistry(args.registry)

    try:
        if args.command == "register":
            # Tum model dosyalari manifestle dogrulanmadan kayit yapilmaz.
            load_verified_artifacts(args.run_dir.resolve())
            sha = registry.register(args.run_dir, note=args.note)
            print(f"KAYDEDILDI: {sha}")
        elif args.command == "promote":
            registry.promote(
                args.sha,
                note=args.note,
                override_reason=args.override_reason,
                gate=gate,
            )
            print(f"YAYINDA: {args.sha}")
        elif args.command == "rollback":
            previous = registry.active()
            sha = registry.rollback(note=args.note)
            print(f"GERI ALINDI: {previous} -> {sha}")
        elif args.command == "retire":
            registry.retire(args.sha, note=args.note)
            print(f"EMEKLI: {args.sha}")
        else:
            models = registry.models()
            if not models:
                print("Kayitli model yok.")
            for sha, info in models.items():
                print(f"{info['status']:10s} {info['run_id']}  {sha}")
                lineage = info.get("lineage")
                if isinstance(lineage, dict):
                    print(
                        f"{'':10s} dataset={lineage.get('dataset_sha256')} "
                        f"schema={lineage.get('schema_sha256')} "
                        f"split={lineage.get('split_sha256')}"
                    )
    except RegistryError as error:
        print(f"HATA: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
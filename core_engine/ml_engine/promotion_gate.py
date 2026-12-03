"""Promotion gate: thresholds an evaluation report must meet before promote.

The gate is opt-in on :class:`~core_engine.ml_engine.registry.ModelRegistry`
(``ModelRegistry(path, promotion_gate=PromotionGate(...))``) and on by default
in ``examples/model_registry.py``. It never promotes anything by itself.

The report is ``<reports_root>/<run_id>/evaluation_report.json`` and must be
bound to the model's manifest SHA-256 (checked by ``load_report``).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

from core_engine.ml_engine.evaluation_report import REPORT_NAME, load_report


@dataclass(frozen=True)
class GateResult:
    passed: bool
    failures: tuple[str, ...]
    metrics: dict[str, float | None]
    thresholds: dict[str, object]

    def to_event(self) -> dict[str, object]:
        return {
            "passed": self.passed,
            "failures": list(self.failures),
            "metrics": dict(self.metrics),
            "thresholds": dict(self.thresholds),
        }


@dataclass(frozen=True)
class PromotionGate:
    reports_root: Path
    min_roc_auc: float = 0.7
    max_ece: float = 0.1
    # Largest of demographic parity and equalized odds gap; None disables it.
    max_fairness_gap: float | None = None
    split: str = "test"

    def check(self, model_sha256: str, run_dir: str | Path) -> GateResult:
        thresholds = {
            key: value for key, value in asdict(self).items() if key != "reports_root"
        }
        run = Path(run_dir)
        report_dir = Path(self.reports_root) / run.name
        metrics: dict[str, float | None] = {}
        if not (report_dir / REPORT_NAME).is_file():
            return GateResult(
                False, (f"Evaluation report missing: {report_dir / REPORT_NAME}",),
                metrics, thresholds,
            )
        try:
            report = load_report(report_dir, run)
        except (ValueError, OSError) as error:
            return GateResult(
                False, (f"Evaluation report invalid: {error}",), metrics, thresholds
            )
        if report.get("model_sha256") != model_sha256:
            return GateResult(
                False, ("Evaluation report belongs to another model.",),
                metrics, thresholds,
            )
        split = report.get("splits", {}).get(self.split)  # type: ignore[union-attr]
        if not isinstance(split, dict):
            return GateResult(
                False, (f"Evaluation report has no '{self.split}' split.",),
                metrics, thresholds,
            )
        failures: list[str] = []
        roc, ece = split.get("roc_auc"), split.get("ece")
        metrics["roc_auc"], metrics["ece"] = roc, ece
        if not isinstance(roc, int | float) or roc < self.min_roc_auc:
            failures.append(f"roc_auc {roc} < min_roc_auc {self.min_roc_auc}")
        if not isinstance(ece, int | float) or ece > self.max_ece:
            failures.append(f"ece {ece} > max_ece {self.max_ece}")
        if self.max_fairness_gap is not None:
            fair = split.get("fairness") or {}
            gaps = [
                fair.get(name)
                for name in ("demographic_parity_gap", "equalized_odds_gap")
            ]
            known = [float(gap) for gap in gaps if isinstance(gap, int | float)]
            gap = max(known) if known else None
            metrics["fairness_gap"] = gap
            if gap is None or gap > self.max_fairness_gap:
                failures.append(
                    f"fairness_gap {gap} > max_fairness_gap {self.max_fairness_gap}"
                )
        return GateResult(not failures, tuple(failures), metrics, thresholds)

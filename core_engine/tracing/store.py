"""SQLAlchemy üzerinden yerel SQLite tahmin kayıtları."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID

from sqlalchemy import (
    JSON,
    URL,
    Boolean,
    Float,
    ForeignKey,
    String,
    create_engine,
    func,
    inspect,
    select,
    text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker


class Base(DeclarativeBase):
    """Veritabanı modellerinin ortak temeli."""


class PredictionTrace(Base):
    """Bir tahmin isteğinin saklanan sonuçları."""

    __tablename__ = "prediction_traces"

    request_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    artifact_id: Mapped[str] = mapped_column(String(128), nullable=False)
    created_at_utc: Mapped[str] = mapped_column(String(40), nullable=False)
    probabilities: Mapped[list[float]] = mapped_column(JSON, nullable=False)
    calibrated: Mapped[bool] = mapped_column(Boolean, nullable=False)
    # Model manifestinin SHA-256 özeti. Sonradan eklendi; eski satırlarda NULL.
    model_sha256: Mapped[str | None] = mapped_column(String(64), nullable=True)


class PredictionOODEvaluation(Base):
    """Bir tahmin isteğinin OOD değerlendirmesi.

    prediction_traces ile request_id üzerinden bire bir bağlıdır.
    Ayrı tablo olduğu için eski tahmin kayıtlarına dokunulmaz.
    """

    __tablename__ = "prediction_ood_evaluations"

    request_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("prediction_traces.request_id"),
        primary_key=True,
    )
    method: Mapped[str] = mapped_column(String(64), nullable=False)
    mode: Mapped[str] = mapped_column(String(16), nullable=False)
    threshold: Mapped[float] = mapped_column(Float, nullable=False)
    scores: Mapped[list[float]] = mapped_column(JSON, nullable=False)
    flagged: Mapped[list[bool]] = mapped_column(JSON, nullable=False)
    # OOD paketinin değişmez kimliği. Sonradan eklendi; eski satırlarda NULL.
    bundle_sha256: Mapped[str | None] = mapped_column(String(64), nullable=True)

class PredictionTrustEvaluation(Base):
    """Bir tahmin isteğinin güven (trust) kararı ve o anki eşikleri.

    prediction_traces ile request_id üzerinden bire bir bağlıdır.
    Eşikler saklanır; politika sonradan değişse de karar açıklanabilir.
    """

    __tablename__ = "prediction_trust_evaluations"

    request_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("prediction_traces.request_id"),
        primary_key=True,
    )
    policy: Mapped[str] = mapped_column(String(64), nullable=False)
    abstain_margin: Mapped[float] = mapped_column(Float, nullable=False)
    reliable_margin: Mapped[float] = mapped_column(Float, nullable=False)
    statuses: Mapped[list[str]] = mapped_column(JSON, nullable=False)


_SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")


def _validate_ood(
    ood: Mapping[str, object], expected_count: int
) -> dict[str, object]:
    """OOD sonucunu kayıttan önce doğrula ve sade bir kopyasını döndür."""
    required = {"method", "mode", "threshold", "scores", "flagged"}
    if not required <= set(ood) <= required | {"bundle_sha256"}:
        raise ValueError(f"OOD alanları {sorted(required)} ve isteğe bağlı bundle_sha256 olmalıdır.")

    bundle_sha256 = ood.get("bundle_sha256")
    if bundle_sha256 is not None and (
        not isinstance(bundle_sha256, str)
        or not _SHA256_PATTERN.fullmatch(bundle_sha256)
    ):
        raise ValueError("bundle_sha256 64 karakterlik küçük harf hex olmalıdır.")

    method, mode = ood["method"], ood["mode"]
    if not isinstance(method, str) or not method or len(method) > 64:
        raise ValueError("OOD method 1–64 karakter olmalıdır.")
    if not isinstance(mode, str) or not mode or len(mode) > 16:
        raise ValueError("OOD mode 1–16 karakter olmalıdır.")

    threshold = ood["threshold"]
    if type(threshold) not in (int, float) or not math.isfinite(threshold):
        raise ValueError("OOD eşiği sonlu bir sayı olmalıdır.")
    if threshold < 0:
        raise ValueError("OOD eşiği negatif olamaz.")

    scores, flagged = list(ood["scores"]), list(ood["flagged"])
    if len(scores) != expected_count or len(flagged) != expected_count:
        raise ValueError("OOD skor/işaret sayısı olasılık sayısıyla eşleşmeli.")
    if any(
        type(v) not in (int, float) or not math.isfinite(v) or v < 0
        for v in scores
    ):
        raise ValueError("OOD skorları sonlu ve negatif olmayan sayılar olmalı.")
    if any(type(v) is not bool for v in flagged):
        raise TypeError("OOD işaretleri bool olmalıdır.")

    return {
        "method": method,
        "mode": mode,
        "threshold": float(threshold),
        "scores": [float(v) for v in scores],
        "flagged": flagged,
        "bundle_sha256": bundle_sha256,
    }


_TRUST_STATUSES = {"reliable", "uncertain", "abstain", "human_review"}

def _validate_trust(
    trust: Mapping[str, object], expected_count: int
) -> dict[str, object]:
    """Trust kararını kayıttan önce doğrula ve sade bir kopyasını döndür."""
    required = {"policy", "abstain_margin", "reliable_margin", "statuses"}
    if set(trust) != required:
        raise ValueError(f"Trust alanları tam olarak {sorted(required)} olmalıdır.")

    policy = trust["policy"]
    if not isinstance(policy, str) or not policy or len(policy) > 64:
        raise ValueError("Trust policy 1–64 karakter olmalıdır.")

    margins = []
    for name in ("abstain_margin", "reliable_margin"):
        value = trust[name]
        if type(value) not in (int, float) or not 0 <= value <= 0.5:
            raise ValueError(f"{name} 0 ile 0.5 arasında olmalıdır.")
        margins.append(float(value))

    statuses = list(trust["statuses"])
    if len(statuses) != expected_count:
        raise ValueError("Trust durum sayısı olasılık sayısıyla eşleşmeli.")
    if any(status not in _TRUST_STATUSES for status in statuses):
        raise ValueError(f"Trust durumları {sorted(_TRUST_STATUSES)} olmalıdır.")

    return {
        "policy": policy,
        "abstain_margin": margins[0],
        "reliable_margin": margins[1],
        "statuses": statuses,
    }


class PredictionTraceStore:
    """Her işlemde ayrı oturum kullanan yerel kayıt deposu.

    create_all ilk tabloları oluşturur; mevcut şemayı migrate etmez.
    Şema değişikliklerini ileride migration sistemiyle yöneteceğiz.
    """

    def __init__(self, database_path: str | Path) -> None:
        path = Path(database_path).resolve()
        path.parent.mkdir(parents=True, exist_ok=True)

        self._engine = create_engine(
            URL.create("sqlite", database=str(path)),
            connect_args={"check_same_thread": False, "timeout": 10},
        )
        self._sessions = sessionmaker(bind=self._engine)

        Base.metadata.create_all(self._engine)
        self._add_missing_columns()

    def _add_missing_columns(self) -> None:
        """Eski veritabanına yeni sütunları veri silmeden ekle.

        create_all var olan tabloya sütun eklemez. Bu küçük adım,
        yalnızca eksik ve boş bırakılabilir (nullable) sütunu ekler.
        Kayıtlara dokunmaz; eski satırlarda değer NULL olur.
        """
        columns = {
            column["name"]
            for column in inspect(self._engine).get_columns(
                "prediction_ood_evaluations"
            )
        }

        trace_columns = {
            column["name"]
            for column in inspect(self._engine).get_columns("prediction_traces")
        }
        if "model_sha256" not in trace_columns:
            with self._engine.begin() as connection:
                connection.execute(
                    text(
                        "ALTER TABLE prediction_traces "
                        "ADD COLUMN model_sha256 VARCHAR(64)"
                    )
                )

        if "bundle_sha256" not in columns:
            with self._engine.begin() as connection:
                connection.execute(
                    text(
                        "ALTER TABLE prediction_ood_evaluations "
                        "ADD COLUMN bundle_sha256 VARCHAR(64)"
                    )
                )

    def save(
        self,
        request_id: str,
        artifact_id: str,
        probabilities: Sequence[float],
        calibrated: bool = False,
        ood: Mapping[str, object] | None = None,
        model_sha256: str | None = None,
        trust: Mapping[str, object] | None = None,
    ) -> None:
        """Yeni kayıt ekle; aynı kimlikle mevcut kaydı değiştirme.

        ood verilirse tahminle aynı transaction içinde kaydedilir:
        ikisinden biri başarısız olursa hiçbiri kalıcı olmaz.
        """
        canonical_id = str(UUID(request_id))

        if (
            not isinstance(artifact_id, str)
            or not artifact_id.strip()
            or len(artifact_id) > 128
        ):
            raise ValueError("Model paket kimliği 1–128 karakter olmalıdır.")

        if type(calibrated) is not bool:
            raise TypeError("calibrated bool olmalıdır.")

        values = list(probabilities)

        if not values:
            raise ValueError("En az bir olasılık gerekli.")

        if any(type(value) not in (int, float) for value in values):
            raise TypeError("Olasılıklar Python sayısal değerleri olmalıdır.")

        if any(
            not math.isfinite(value) or not 0 <= value <= 1
            for value in values
        ):
            raise ValueError("Olasılıklar sonlu ve 0–1 arasında olmalıdır.")

        if model_sha256 is not None and (
            not isinstance(model_sha256, str)
            or not _SHA256_PATTERN.fullmatch(model_sha256)
        ):
            raise ValueError("model_sha256 64 karakterlik küçük harf hex olmalıdır.")

        ood_values = None if ood is None else _validate_ood(ood, len(values))
        trust_values = (
            None if trust is None else _validate_trust(trust, len(values))
        )

        with self._sessions.begin() as session:
            session.add(
                PredictionTrace(
                    request_id=canonical_id,
                    artifact_id=artifact_id,
                    created_at_utc=datetime.now(timezone.utc).isoformat(),
                    probabilities=[float(value) for value in values],
                    calibrated=calibrated,
                    model_sha256=model_sha256,
                )
            )

            if ood_values is not None:
                # Önce tahmin satırı yazılsın; OOD satırı ona bağlı.
                session.flush()
                session.add(
                    PredictionOODEvaluation(request_id=canonical_id, **ood_values)
                )

            if trust_values is not None:
                # Trust satırı da tahmin satırına bağlı; aynı transaction.
                session.flush()
                session.add(
                    PredictionTrustEvaluation(request_id=canonical_id, **trust_values)
                )

    def get(self, request_id: str) -> dict[str, object] | None:
        """Kayıt yoksa None; varsa oturumdan bağımsız sonuç döndür."""
        canonical_id = str(UUID(request_id))

        with self._sessions() as session:
            trace = session.get(PredictionTrace, canonical_id)

            if trace is None:
                return None

            evaluation = session.get(PredictionOODEvaluation, canonical_id)

            # OOD'siz eski kayıtlar ve OOD yapılandırılmamış istekler None döner.
            ood = (
                None
                if evaluation is None
                else {
                    "method": evaluation.method,
                    "mode": evaluation.mode,
                    "threshold": evaluation.threshold,
                    "scores": list(evaluation.scores),
                    "flagged": list(evaluation.flagged),
                    "bundle_sha256": evaluation.bundle_sha256,
                }
            )

            trust_row = session.get(PredictionTrustEvaluation, canonical_id)
            trust = (
                None
                if trust_row is None
                else {
                    "policy": trust_row.policy,
                    "abstain_margin": trust_row.abstain_margin,
                    "reliable_margin": trust_row.reliable_margin,
                    "statuses": list(trust_row.statuses),
                }
            )

            return {
                "request_id": trace.request_id,
                "artifact_id": trace.artifact_id,
                "created_at_utc": trace.created_at_utc,
                "probabilities": list(trace.probabilities),
                "calibrated": trace.calibrated,
                "ood": ood,
                "model_sha256": trace.model_sha256,
                "trust": trust,
            }

    def list_recent(
        self, limit: int = 20, offset: int = 0
    ) -> tuple[int, list[dict[str, object]]]:
        """Kayıtları yeniden eskiye özet olarak döndür (salt okunur).

        Dönüş: (toplam kayıt sayısı, bu sayfadaki özetler). Ayrıntı için get().
        """
        if not 1 <= limit <= 100:
            raise ValueError("limit 1-100 arasında olmalıdır.")
        if offset < 0:
            raise ValueError("offset negatif olamaz.")

        with self._sessions() as session:
            total = session.scalar(select(func.count()).select_from(PredictionTrace))
            rows = session.scalars(
                select(PredictionTrace)
                .order_by(
                    PredictionTrace.created_at_utc.desc(),
                    PredictionTrace.request_id,
                )
                .limit(limit)
                .offset(offset)
            ).all()
            items = [
                {
                    "request_id": row.request_id,
                    "artifact_id": row.artifact_id,
                    "created_at_utc": row.created_at_utc,
                    "record_count": len(row.probabilities),
                    "calibrated": row.calibrated,
                    "model_sha256": row.model_sha256,
                }
                for row in rows
            ]
        return int(total or 0), items

    def recent_values(
        self, last: int, model_sha256: str | None, calibrated: bool
    ) -> dict[str, object]:
        """Drift için son isteklerin olasılık ve OOD değerleri (salt okunur).

        Yalnızca aynı modele ve aynı kalibrasyon durumuna ait kayıtlar alınır.
        """
        if not 1 <= last <= 10000:
            raise ValueError("last 1-10000 arasında olmalıdır.")
        with self._sessions() as session:
            rows = session.execute(
                select(PredictionTrace, PredictionOODEvaluation)
                .outerjoin(
                    PredictionOODEvaluation,
                    PredictionOODEvaluation.request_id == PredictionTrace.request_id,
                )
                .where(
                    PredictionTrace.model_sha256 == model_sha256,
                    PredictionTrace.calibrated == calibrated,
                )
                .order_by(PredictionTrace.created_at_utc.desc())
                .limit(last)
            ).all()
            probabilities: list[float] = []
            scores: list[float] = []
            flags: list[bool] = []
            for trace, ood in rows:
                probabilities.extend(float(p) for p in trace.probabilities)
                if ood is not None:
                    scores.extend(float(s) for s in ood.scores)
                    flags.extend(bool(f) for f in ood.flagged)
        return {
            "requests": len(rows),
            "probabilities": probabilities,
            "ood_scores": scores,
            "ood_flags": flags,
        }

    def close(self) -> None:
        """Veritabanı bağlantı havuzunu serbest bırak."""
        self._engine.dispose()
"""SQLAlchemy üzerinden yerel SQLite tahmin kayıtları."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import UUID

from sqlalchemy import (
    JSON,
    URL,
    Boolean,
    CheckConstraint,
    Float,
    ForeignKey,
    Integer,
    String,
    UniqueConstraint,
    create_engine,
    delete,
    func,
    inspect,
    select,
    text,
)
from sqlalchemy.exc import IntegrityError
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
    # Kullanılan kalibrasyon paketinin kimliği; kalibrasyonsuz ve eski satırlarda NULL.
    calibration_sha256: Mapped[str | None] = mapped_column(
        String(64), nullable=True
    )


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


class PredictionFeedback(Base):
    """Bir tahmin kaydının gerçek etiketi (geri bildirim).

    Yalnızca eklenir; aynı (request_id, record_index) için ikinci etiket reddedilir.
    model_sha256 yazma anında tahmin kaydından kopyalanır.
    """

    __tablename__ = "prediction_feedback"
    __table_args__ = (
        UniqueConstraint("request_id", "record_index", name="uq_feedback_record"),
        CheckConstraint("label IN (0, 1)", name="ck_feedback_label"),
        CheckConstraint("record_index >= 0", name="ck_feedback_index"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    request_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("prediction_traces.request_id"), nullable=False
    )
    record_index: Mapped[int] = mapped_column(Integer, nullable=False)
    label: Mapped[int] = mapped_column(Integer, nullable=False)
    source: Mapped[str | None] = mapped_column(String(64), nullable=True)
    model_sha256: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at_utc: Mapped[str] = mapped_column(String(40), nullable=False)


class PredictionInput(Base):
    """Bir tahmin kaydının model girdileri (yalnızca modelin özellik alanları).

    İsteğe bağlıdır (ML_STORE_INPUTS); tahminle aynı transaction içinde yazılır.
    """

    __tablename__ = "prediction_inputs"

    request_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("prediction_traces.request_id"), primary_key=True
    )
    record_index: Mapped[int] = mapped_column(Integer, primary_key=True)
    numerical: Mapped[dict[str, float]] = mapped_column(JSON, nullable=False)
    categorical: Mapped[dict[str, int]] = mapped_column(JSON, nullable=False)
    created_at_utc: Mapped[str] = mapped_column(String(40), nullable=False)


class FeedbackConflictError(Exception):
    """Bu kayıt için daha önce etiket verilmiş; ilk etiket korunur."""


class FeedbackTargetNotFoundError(LookupError):
    """request_id veya record_index bir tahmin kaydına karşılık gelmiyor."""


_FEEDBACK_SOURCE_MAX = 64


def _validate_inputs(
    inputs: Sequence[Mapping[str, Mapping[str, object]]], expected_count: int
) -> list[dict[str, dict[str, object]]]:
    """Girdi kayıtlarını doğrula; yalnızca numerical/categorical sözlükleri kabul et."""
    records = list(inputs)
    if len(records) != expected_count:
        raise ValueError("Girdi kayıt sayısı olasılık sayısıyla eşleşmeli.")
    cleaned = []
    for record in records:
        if set(record) != {"numerical", "categorical"}:
            raise ValueError("Girdi kaydı yalnızca numerical ve categorical içermeli.")
        numerical = dict(record["numerical"])
        categorical = dict(record["categorical"])
        for name, value in numerical.items():
            if (
                not isinstance(name, str)
                or type(value) not in (int, float)
                or not math.isfinite(value)
            ):
                raise ValueError("Sayısal girdiler sonlu sayı olmalıdır.")
        for name, value in categorical.items():
            if not isinstance(name, str) or type(value) is not int:
                raise ValueError("Kategorik girdiler tam sayı olmalıdır.")
        cleaned.append(
            {
                "numerical": {k: float(v) for k, v in numerical.items()},
                "categorical": categorical,
            }
        )
    return cleaned


def _utc_text(moment: datetime) -> str:
    if moment.tzinfo is None:
        raise ValueError("Zaman bilgisi saat dilimi içermeli.")
    return moment.astimezone(timezone.utc).isoformat()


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


# Şema sürümü (schema_version tablosu, tek satır):
#   v1: schema_version tablosundan önceki tüm şema (prediction_traces,
#       OOD/trust/feedback/input tabloları, sonradan eklenen nullable sütunlar).
#       Tablosu olmayan eski veritabanları v1 kabul edilir.
#   v2: schema_version tablosu eklendi (yalnızca ek; diğer tablolar aynı).
# Kod sürümünden yeni bir veritabanı açılmaz (fail-closed); sürüm asla düşürülmez.
SCHEMA_VERSION = 2


class SchemaVersionError(RuntimeError):
    """Veritabanı şeması bu kodun desteklediğinden daha yeni."""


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

        # Hiçbir şeyi değiştirmeden önce sürümü kontrol et (fail-closed).
        try:
            self._check_schema_version()
            Base.metadata.create_all(self._engine)
            self._add_missing_columns()
            self.schema_version = self._ensure_schema_version()
        except BaseException:
            self._engine.dispose()
            raise

    def _read_schema_version(self) -> int | None:
        if not inspect(self._engine).has_table("schema_version"):
            return None
        with self._engine.connect() as connection:
            value = connection.execute(
                text("SELECT MAX(version) FROM schema_version")
            ).scalar()
        return None if value is None else int(value)

    def _check_schema_version(self) -> None:
        stored = self._read_schema_version()
        if stored is not None and stored > SCHEMA_VERSION:
            raise SchemaVersionError(
                f"Veritabanı şema sürümü {stored}, bu kod en fazla "
                f"{SCHEMA_VERSION} destekliyor; daha yeni bir sürümle açın."
            )

    def _ensure_schema_version(self) -> int:
        """schema_version tablosunu oluştur/yükselt; asla düşürme."""
        now = datetime.now(timezone.utc).isoformat()
        with self._engine.begin() as connection:
            connection.execute(
                text(
                    "CREATE TABLE IF NOT EXISTS schema_version ("
                    "id INTEGER PRIMARY KEY CHECK (id = 1), "
                    "version INTEGER NOT NULL, "
                    "updated_at_utc VARCHAR(40) NOT NULL)"
                )
            )
            stored = connection.execute(
                text("SELECT version FROM schema_version WHERE id = 1")
            ).scalar()
            if stored is None:
                connection.execute(
                    text(
                        "INSERT INTO schema_version (id, version, updated_at_utc) "
                        "VALUES (1, :v, :t)"
                    ),
                    {"v": SCHEMA_VERSION, "t": now},
                )
                return SCHEMA_VERSION
            stored = int(stored)
            if stored > SCHEMA_VERSION:
                raise SchemaVersionError(
                    f"Veritabanı şema sürümü {stored}, bu kod en fazla "
                    f"{SCHEMA_VERSION} destekliyor."
                )
            if stored < SCHEMA_VERSION:
                connection.execute(
                    text(
                        "UPDATE schema_version SET version = :v, updated_at_utc = :t "
                        "WHERE id = 1 AND version < :v"
                    ),
                    {"v": SCHEMA_VERSION, "t": now},
                )
            return SCHEMA_VERSION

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

        if "calibration_sha256" not in trace_columns:
            with self._engine.begin() as connection:
                connection.execute(
                    text(
                        "ALTER TABLE prediction_traces "
                        "ADD COLUMN calibration_sha256 VARCHAR(64)"
                    )
                )

        # Performans/drift sorguları için; var olan satırları değiştirmez.
        with self._engine.begin() as connection:
            connection.execute(
                text(
                    "CREATE INDEX IF NOT EXISTS ix_prediction_traces_model_created "
                    "ON prediction_traces (model_sha256, created_at_utc)"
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
        calibration_sha256: str | None = None,
        inputs: Sequence[Mapping[str, Mapping[str, object]]] | None = None,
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

        if calibration_sha256 is not None and (
            not isinstance(calibration_sha256, str)
            or not _SHA256_PATTERN.fullmatch(calibration_sha256)
        ):
            raise ValueError(
                "calibration_sha256 64 karakterlik küçük harf hex olmalıdır."
            )
        if calibration_sha256 is not None and not calibrated:
            raise ValueError("Kalibrasyon kimliği yalnızca kalibre kayıtta olabilir.")

        input_values = (
            None if inputs is None else _validate_inputs(inputs, len(values))
        )
        ood_values = None if ood is None else _validate_ood(ood, len(values))
        trust_values = (
            None if trust is None else _validate_trust(trust, len(values))
        )

        created_at = datetime.now(timezone.utc).isoformat()
        with self._sessions.begin() as session:
            session.add(
                PredictionTrace(
                    request_id=canonical_id,
                    artifact_id=artifact_id,
                    created_at_utc=created_at,
                    probabilities=[float(value) for value in values],
                    calibrated=calibrated,
                    model_sha256=model_sha256,
                    calibration_sha256=calibration_sha256,
                )
            )

            if input_values is not None:
                # Girdiler de aynı transaction içinde: ya hepsi ya hiçbiri.
                session.flush()
                session.add_all(
                    PredictionInput(
                        request_id=canonical_id,
                        record_index=index,
                        created_at_utc=created_at,
                        **record,
                    )
                    for index, record in enumerate(input_values)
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

    def get(
        self, request_id: str, extended: bool = False
    ) -> dict[str, object] | None:
        """Kayıt yoksa None; varsa oturumdan bağımsız sonuç döndür.

        extended=True ise calibration_sha256 ve (varsa) inputs da eklenir;
        varsayılan dönüş biçimi geriye uyumlu kalır.
        """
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

            result: dict[str, object] = {
                "request_id": trace.request_id,
                "artifact_id": trace.artifact_id,
                "created_at_utc": trace.created_at_utc,
                "probabilities": list(trace.probabilities),
                "calibrated": trace.calibrated,
                "ood": ood,
                "model_sha256": trace.model_sha256,
                "trust": trust,
            }
            if not extended:
                return result

            input_rows = session.scalars(
                select(PredictionInput)
                .where(PredictionInput.request_id == canonical_id)
                .order_by(PredictionInput.record_index)
            ).all()
            inputs = (
                [
                    {
                        "numerical": dict(row.numerical),
                        "categorical": dict(row.categorical),
                    }
                    for row in input_rows
                ]
                if input_rows
                else None
            )

            result["calibration_sha256"] = trace.calibration_sha256
            result["inputs"] = inputs
            return result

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

    def _recent_traces(
        self,
        session,
        last: int,
        model_sha256: str | None,
        calibrated: bool,
        calibration_sha256: str | None | object = ...,
    ) -> list[tuple[PredictionTrace, int]]:
        """Son kayıtları (istek, kullanılacak kayıt sayısı) olarak döndür.

        last istek değil tahmin KAYDI sayısını sınırlar. Sıra belirlidir:
        created_at_utc, sonra request_id (yeniden eskiye).
        """
        conditions = [
            PredictionTrace.model_sha256 == model_sha256,
            PredictionTrace.calibrated == calibrated,
        ]
        if calibration_sha256 is not ...:
            conditions.append(
                PredictionTrace.calibration_sha256.is_(None)
                if calibration_sha256 is None
                else PredictionTrace.calibration_sha256 == calibration_sha256
            )
        # Her istek en az bir kayıt içerir; last istek yeterlidir.
        traces = session.scalars(
            select(PredictionTrace)
            .where(*conditions)
            .order_by(
                PredictionTrace.created_at_utc.desc(),
                PredictionTrace.request_id.desc(),
            )
            .limit(last)
        ).all()
        selected: list[tuple[PredictionTrace, int]] = []
        remaining = last
        for trace in traces:
            if remaining <= 0:
                break
            take = min(remaining, len(trace.probabilities))
            selected.append((trace, take))
            remaining -= take
        return selected

    def recent_values(
        self, last: int, model_sha256: str | None, calibrated: bool
    ) -> dict[str, object]:
        """Drift için son tahmin kayıtlarının olasılık, OOD ve girdi değerleri.

        Yalnızca aynı modele ve aynı kalibrasyon durumuna ait kayıtlar alınır.
        last tahmin kaydı (istek değil) sayısıdır. Salt okunur.
        """
        if not 1 <= last <= 10000:
            raise ValueError("last 1-10000 arasında olmalıdır.")
        probabilities: list[float] = []
        scores: list[float] = []
        flags: list[bool] = []
        features: dict[str, list[float]] = {}
        input_records = 0
        with self._sessions() as session:
            selected = self._recent_traces(session, last, model_sha256, calibrated)
            ids = [trace.request_id for trace, _ in selected]
            oods = {
                row.request_id: row
                for row in session.scalars(
                    select(PredictionOODEvaluation).where(
                        PredictionOODEvaluation.request_id.in_(ids)
                    )
                )
            } if ids else {}
            inputs: dict[tuple[str, int], PredictionInput] = {
                (row.request_id, row.record_index): row
                for row in session.scalars(
                    select(PredictionInput).where(PredictionInput.request_id.in_(ids))
                )
            } if ids else {}
            for trace, take in selected:
                probabilities.extend(float(p) for p in trace.probabilities[:take])
                ood = oods.get(trace.request_id)
                if ood is not None:
                    scores.extend(float(v) for v in ood.scores[:take])
                    flags.extend(bool(v) for v in ood.flagged[:take])
                for index in range(take):
                    row = inputs.get((trace.request_id, index))
                    if row is None:
                        continue
                    input_records += 1
                    for name, value in row.numerical.items():
                        features.setdefault(name, []).append(float(value))
        return {
            "requests": len(selected),
            "probabilities": probabilities,
            "ood_scores": scores,
            "ood_flags": flags,
            "input_records": input_records,
            "features": features,
        }

    def add_feedback(
        self,
        request_id: str,
        record_index: int,
        label: int,
        source: str | None = None,
    ) -> dict[str, object]:
        """Bir tahmin kaydına gerçek etiket ekle (yalnızca ekleme).

        Bilinmeyen kayıt: FeedbackTargetNotFoundError. Tekrar: FeedbackConflictError.
        model_sha256 tahmin kaydından kopyalanır.
        """
        canonical_id = str(UUID(request_id))
        if type(record_index) is not int or record_index < 0:
            raise ValueError("record_index negatif olmayan tam sayı olmalıdır.")
        if type(label) is not int or label not in (0, 1):
            raise ValueError("label 0 veya 1 olmalıdır.")
        if source is not None and (
            not isinstance(source, str) or len(source) > _FEEDBACK_SOURCE_MAX
        ):
            raise ValueError("source en fazla 64 karakter olmalıdır.")

        try:
            with self._sessions.begin() as session:
                trace = session.get(PredictionTrace, canonical_id)
                if trace is None or record_index >= len(trace.probabilities):
                    raise FeedbackTargetNotFoundError(canonical_id)
                existing = session.scalar(
                    select(PredictionFeedback.id).where(
                        PredictionFeedback.request_id == canonical_id,
                        PredictionFeedback.record_index == record_index,
                    )
                )
                if existing is not None:
                    raise FeedbackConflictError(canonical_id)
                row = PredictionFeedback(
                    request_id=canonical_id,
                    record_index=record_index,
                    label=label,
                    source=source,
                    model_sha256=trace.model_sha256,
                    created_at_utc=datetime.now(timezone.utc).isoformat(),
                )
                session.add(row)
                session.flush()
                result = {
                    "id": row.id,
                    "request_id": row.request_id,
                    "record_index": row.record_index,
                    "label": row.label,
                    "source": row.source,
                    "model_sha256": row.model_sha256,
                    "created_at_utc": row.created_at_utc,
                }
        except IntegrityError as error:
            # Eşzamanlı ikinci yazım UNIQUE kısıtına takılır.
            raise FeedbackConflictError(canonical_id) from error
        return result

    def labeled_values(
        self,
        last: int,
        model_sha256: str | None,
        calibration_sha256: str | None,
    ) -> dict[str, object]:
        """Performans için son kayıtlardan yalnızca etiketli olanlar (salt okunur).

        Kayıt seçimi sunulan model ve kalibrasyon kimliğiyle sınırlıdır.
        Etiketsiz kayıtlar yalnızca toplam sayıya girer, ölçüme girmez.
        """
        if not 1 <= last <= 10000:
            raise ValueError("last 1-10000 arasında olmalıdır.")
        probabilities: list[float] = []
        labels: list[int] = []
        total = 0
        with self._sessions() as session:
            selected = self._recent_traces(
                session,
                last,
                model_sha256,
                calibration_sha256 is not None,
                calibration_sha256,
            )
            ids = [trace.request_id for trace, _ in selected]
            feedback = {
                (row.request_id, row.record_index): row.label
                for row in session.scalars(
                    select(PredictionFeedback).where(
                        PredictionFeedback.request_id.in_(ids),
                        PredictionFeedback.model_sha256 == model_sha256,
                    )
                )
            } if ids else {}
            for trace, take in selected:
                total += take
                for index in range(take):
                    label = feedback.get((trace.request_id, index))
                    if label is not None:
                        probabilities.append(float(trace.probabilities[index]))
                        labels.append(int(label))
        return {"records": total, "probabilities": probabilities, "labels": labels}

    def purge_inputs_older_than(self, days: int, now: datetime) -> int:
        """Yalnızca prediction_inputs satırlarından eskileri sil; sayıyı döndür.

        Otomatik çağrılmaz. Tahmin, OOD, trust ve geri bildirim kayıtlarına dokunmaz.
        """
        if type(days) is not int or days <= 0:
            raise ValueError("days pozitif tam sayı olmalıdır.")
        cutoff = _utc_text(now - timedelta(days=days))
        with self._sessions.begin() as session:
            result = session.execute(
                delete(PredictionInput).where(PredictionInput.created_at_utc < cutoff)
            )
            return int(result.rowcount or 0)

    def count_inputs_older_than(self, days: int, now: datetime) -> tuple[int, int]:
        """(toplam girdi satırı, silinecek eski satır) sayıları (salt okunur)."""
        if type(days) is not int or days <= 0:
            raise ValueError("days pozitif tam sayı olmalıdır.")
        cutoff = _utc_text(now - timedelta(days=days))
        with self._sessions() as session:
            total = session.scalar(select(func.count()).select_from(PredictionInput))
            old = session.scalar(
                select(func.count())
                .select_from(PredictionInput)
                .where(PredictionInput.created_at_utc < cutoff)
            )
        return int(total or 0), int(old or 0)

    def close(self) -> None:
        """Veritabanı bağlantı havuzunu serbest bırak."""
        self._engine.dispose()
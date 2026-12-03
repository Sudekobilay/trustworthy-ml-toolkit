"""Yalnizca ekleme yapilan (append-only) model kayit defteri.

Her satir bir JSON olaydir: registered, promoted, retired. Eski satirlar
asla degistirilmez; guncel durum olaylar bastan okunarak hesaplanir.
Model kimligi, dogrulanan integrity_manifest.json dosyasinin SHA-256 ozetidir.
"""

from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from core_engine.ml_engine.lineage import read_run_lineage_summary
from core_engine.security.integrity import sha256_file

_SHA = re.compile(r"^[0-9a-f]{64}$")
_EVENTS = {"registered", "promoted", "retired"}


class RegistryError(ValueError):
    """Kayit defteri kurallarina aykiri islem veya bozuk kayit."""


def manifest_sha256(run_dir: Path) -> str:
    """Model klasorundeki manifestin SHA-256 ozeti (model kimligi)."""
    manifest = Path(run_dir) / "integrity_manifest.json"
    if not manifest.is_file():
        raise RegistryError("integrity_manifest.json bulunamadi.")
    return sha256_file(manifest)


class ModelRegistry:
    def __init__(
        self,
        path: Path,
        lock_timeout: float = 10.0,
        promotion_gate: Any | None = None,
    ) -> None:
        """promotion_gate: object with ``check(sha, run_dir) -> GateResult``
        (see promotion_gate.PromotionGate). None keeps the legacy ungated
        behaviour; the CLI enables the gate by default.
        """
        self.path = Path(path)
        self.lock_timeout = lock_timeout
        self.promotion_gate = promotion_gate

    @property
    def lock_path(self) -> Path:
        return self.path.with_name(self.path.name + ".lock")

    @contextmanager
    def _locked(self) -> Iterator[None]:
        """Surecler arasi kilit: O_CREAT|O_EXCL ile <registry>.lock dosyasi.

        Kilit alinamazsa geri cekilmeli tekrar denenir; zaman asiminda
        RegistryError. Kilit her durumda finally icinde silinir.
        """
        self.path.parent.mkdir(parents=True, exist_ok=True)
        deadline = time.monotonic() + self.lock_timeout
        delay = 0.005
        while True:
            try:
                fd = os.open(self.lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                break
            except (FileExistsError, PermissionError) as error:
                # Windows'ta silinmekte olan dosya PermissionError verebilir.
                if time.monotonic() >= deadline:
                    raise RegistryError(
                        f"Kayit defteri kilidi alinamadi ({self.lock_timeout}s): "
                        f"{self.lock_path}. Calisan baska bir islem yoksa bu eski "
                        "(stale) kilit dosyasi elle silinebilir."
                    ) from error
                time.sleep(delay)
                delay = min(delay * 2, 0.1)
        try:
            try:
                os.write(fd, str(os.getpid()).encode("ascii"))
            finally:
                os.close(fd)
            yield
        finally:
            try:
                os.remove(self.lock_path)
            except FileNotFoundError:
                pass

    def events(self) -> list[dict[str, object]]:
        if not self.path.exists():
            return []
        events: list[dict[str, object]] = []
        with self.path.open(encoding="utf-8") as handle:
            for number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError as error:
                    raise RegistryError(f"Bozuk kayit satiri: {number}") from error
                if (
                    not isinstance(event, dict)
                    or event.get("event") not in _EVENTS
                    or not _SHA.match(str(event.get("model_sha256", "")))
                ):
                    raise RegistryError(f"Gecersiz kayit satiri: {number}")
                events.append(event)
        return events

    def models(self) -> dict[str, dict[str, object]]:
        """sha -> {run_id, status[, lineage]}.

        status: registered, active, inactive, retired. ``lineage`` (dataset,
        schema and split hashes) is present only for events that recorded it.
        """
        models: dict[str, dict[str, object]] = {}
        active: str | None = None
        for event in self.events():
            sha = str(event["model_sha256"])
            if event["event"] == "registered":
                models[sha] = {"run_id": event.get("run_id"), "status": "registered"}
                if isinstance(event.get("lineage"), dict):
                    models[sha]["lineage"] = event["lineage"]
            elif event["event"] == "promoted":
                if active is not None:
                    models[active]["status"] = "inactive"
                models[sha]["status"] = "active"
                active = sha
            else:
                models[sha]["status"] = "retired"
                if active == sha:
                    active = None
        return models

    def active(self) -> str | None:
        for sha, info in self.models().items():
            if info["status"] == "active":
                return sha
        return None

    def register(self, run_dir: Path, note: str = "") -> str:
        with self._locked():
            return self._register(run_dir, note)

    def _register(self, run_dir: Path, note: str) -> str:
        sha = manifest_sha256(run_dir)
        if sha in self.models():
            raise RegistryError("Bu model zaten kayitli.")
        event: dict[str, object] = {
            "event": "registered",
            "model_sha256": sha,
            "run_id": Path(run_dir).name,
            "run_dir": str(Path(run_dir).resolve()),
            "note": note,
        }
        lineage = read_run_lineage_summary(Path(run_dir))
        if lineage is not None:
            event["lineage"] = lineage
        self._append(event)
        return sha

    def promote(
        self,
        model_sha256: str,
        note: str = "",
        override_reason: str | None = None,
        gate: Any | None = None,
    ) -> None:
        """Promote; with a gate, failed checks need an explicit override reason.

        ``gate`` (optional, e.g. ``PromotionGate``) applies to this call only
        and takes precedence over the instance's ``promotion_gate``; with
        neither, promotion is ungated (legacy behaviour). An override is
        recorded in the event (``gate_override``) together with the failures
        it bypassed.
        """
        with self._locked():
            self._promote(model_sha256, note, override_reason, gate)

    def _promote(
        self,
        model_sha256: str,
        note: str,
        override_reason: str | None = None,
        gate: Any | None = None,
    ) -> None:
        gate = gate if gate is not None else self.promotion_gate
        status = self._status(model_sha256)
        if status == "retired":
            raise RegistryError("Emekli model yayina alinamaz.")
        if status == "active":
            raise RegistryError("Model zaten aktif.")
        if override_reason is not None and not override_reason.strip():
            raise RegistryError("Override icin bos olmayan bir gerekce gerekli.")
        event: dict[str, object] = {
            "event": "promoted",
            "model_sha256": model_sha256,
            "note": note,
        }
        if gate is not None:
            run_dir = self._run_dir(model_sha256)
            result = gate.check(model_sha256, run_dir)
            event["gate"] = result.to_event()
            if not result.passed:
                if override_reason is None:
                    raise RegistryError(
                        "Promotion gate failed: " + "; ".join(result.failures)
                        + ". Use an explicit override with a reason to bypass."
                    )
                event["gate_override"] = {
                    "reason": override_reason.strip(),
                    "failures": list(result.failures),
                }
        elif override_reason is not None:
            event["gate_override"] = {"reason": override_reason.strip(), "failures": []}
        self._append(event)

    def _run_dir(self, model_sha256: str) -> Path:
        for event in self.events():
            if event["event"] == "registered" and event["model_sha256"] == model_sha256:
                run_dir = event.get("run_dir")
                if isinstance(run_dir, str) and run_dir:
                    return Path(run_dir)
        raise RegistryError("Kayitta run_dir yok; kapi kontrol edilemiyor.")

    def rollback(self, note: str = "") -> str:
        with self._locked():
            return self._rollback(note)

    def _rollback(self, note: str) -> str:
        """Bir onceki aktif modeli yeniden yayina al (yeni olay eklenir).

        Hedef: su anki aktif modelden once en son aktif olan, emekli olmayan
        model. Eski satirlar degismez; geri alma bir 'promoted' olayidir.
        """
        current = self.active()
        if current is None:
            raise RegistryError("Aktif model yok; geri alinacak bir sey yok.")
        models = self.models()
        promoted = [
            str(event["model_sha256"])
            for event in self.events()
            if event["event"] == "promoted"
        ]
        for sha in reversed(promoted):
            if sha != current and models[sha]["status"] != "retired":
                self._append(
                    {
                        "event": "promoted",
                        "model_sha256": sha,
                        "rollback_from": current,
                        "note": note or "rollback",
                    }
                )
                return sha
        raise RegistryError("Geri donulecek onceki bir model yok.")

    def retire(self, model_sha256: str, note: str = "") -> None:
        with self._locked():
            self._retire(model_sha256, note)

    def _retire(self, model_sha256: str, note: str) -> None:
        if self._status(model_sha256) == "retired":
            raise RegistryError("Model zaten emekli.")
        self._append({"event": "retired", "model_sha256": model_sha256, "note": note})

    def _status(self, model_sha256: str) -> str:
        if not _SHA.match(model_sha256):
            raise RegistryError("Gecersiz SHA-256.")
        info = self.models().get(model_sha256)
        if info is None:
            raise RegistryError("Model kayitli degil.")
        return str(info["status"])

    def _append(self, event: dict[str, object]) -> None:
        event["at_utc"] = datetime.now(UTC).isoformat()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(event, ensure_ascii=False, sort_keys=True) + "\n"
        data = line.encode("utf-8")
        # Tek write + flush + fsync; ikili kip Windows'ta satir sonu cevirisini onler.
        with self.path.open("ab", buffering=0) as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
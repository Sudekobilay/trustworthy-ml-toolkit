"""Model kayit defteri (registry) testleri."""

import hashlib
from pathlib import Path

import pytest

from core_engine.ml_engine.registry import ModelRegistry, RegistryError


def _run(root: Path, name: str) -> Path:
    run = root / name
    run.mkdir()
    (run / "integrity_manifest.json").write_text(f'{{"run": "{name}"}}', encoding="utf-8")
    return run


def _sha(run: Path) -> str:
    return hashlib.sha256((run / "integrity_manifest.json").read_bytes()).hexdigest()


def test_register_uses_manifest_sha(tmp_path: Path) -> None:
    registry = ModelRegistry(tmp_path / "events.jsonl")
    run = _run(tmp_path, "run_a")
    sha = registry.register(run)
    assert sha == _sha(run)
    assert registry.models()[sha] == {"run_id": "run_a", "status": "registered"}
    assert registry.active() is None


def test_duplicate_register_is_rejected(tmp_path: Path) -> None:
    registry = ModelRegistry(tmp_path / "events.jsonl")
    run = _run(tmp_path, "run_a")
    registry.register(run)
    with pytest.raises(RegistryError):
        registry.register(run)


def test_promote_and_rollback(tmp_path: Path) -> None:
    registry = ModelRegistry(tmp_path / "events.jsonl")
    first = registry.register(_run(tmp_path, "run_a"))
    second = registry.register(_run(tmp_path, "run_b"))
    registry.promote(first)
    registry.promote(second)
    assert registry.active() == second
    assert registry.models()[first]["status"] == "inactive"
    registry.promote(first)
    assert registry.active() == first
    assert registry.models()[second]["status"] == "inactive"


def test_retired_model_cannot_be_promoted(tmp_path: Path) -> None:
    registry = ModelRegistry(tmp_path / "events.jsonl")
    sha = registry.register(_run(tmp_path, "run_a"))
    registry.promote(sha)
    registry.retire(sha)
    assert registry.active() is None
    with pytest.raises(RegistryError):
        registry.promote(sha)


def test_unknown_or_invalid_sha_is_rejected(tmp_path: Path) -> None:
    registry = ModelRegistry(tmp_path / "events.jsonl")
    with pytest.raises(RegistryError):
        registry.promote("a" * 64)
    with pytest.raises(RegistryError):
        registry.promote("not-a-sha")


def test_corrupt_line_raises(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    path.write_text("{bozuk\n", encoding="utf-8")
    with pytest.raises(RegistryError):
        ModelRegistry(path).events()


def test_missing_manifest_raises(tmp_path: Path) -> None:
    run = tmp_path / "empty_run"
    run.mkdir()
    with pytest.raises(RegistryError):
        ModelRegistry(tmp_path / "events.jsonl").register(run)


def test_file_is_append_only(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    registry = ModelRegistry(path)
    sha = registry.register(_run(tmp_path, "run_a"))
    before = path.read_bytes()
    registry.promote(sha)
    registry.retire(sha)
    after = path.read_bytes()
    assert after.startswith(before)
    assert len(registry.events()) == 3


def _three_models(tmp_path: Path) -> tuple[ModelRegistry, str, str, str]:
    registry = ModelRegistry(tmp_path / "events.jsonl")
    a, b, c = (registry.register(_run(tmp_path, n)) for n in ("run_a", "run_b", "run_c"))
    return registry, a, b, c


def test_rollback_returns_to_previous_active(tmp_path: Path) -> None:
    registry, a, b, _ = _three_models(tmp_path)
    registry.promote(a)
    registry.promote(b)
    assert registry.rollback(note="b bozuk") == a
    assert registry.active() == a
    assert registry.models()[b]["status"] == "inactive"
    last = registry.events()[-1]
    assert last["rollback_from"] == b and last["note"] == "b bozuk"


def test_rollback_skips_retired_models(tmp_path: Path) -> None:
    registry, a, b, c = _three_models(tmp_path)
    registry.promote(a)
    registry.promote(b)
    registry.promote(c)
    registry.retire(b)
    assert registry.rollback() == a


def test_rollback_twice_goes_back_and_forth(tmp_path: Path) -> None:
    registry, a, b, _ = _three_models(tmp_path)
    registry.promote(a)
    registry.promote(b)
    registry.rollback()
    assert registry.rollback() == b


def test_rollback_without_previous_model_is_rejected(tmp_path: Path) -> None:
    registry, a, _, _ = _three_models(tmp_path)
    with pytest.raises(RegistryError):
        registry.rollback()
    registry.promote(a)
    before = registry.path.read_bytes()
    with pytest.raises(RegistryError):
        registry.rollback()
    assert registry.path.read_bytes() == before


def test_rollback_keeps_old_lines(tmp_path: Path) -> None:
    registry, a, b, _ = _three_models(tmp_path)
    registry.promote(a)
    registry.promote(b)
    before = registry.path.read_bytes()
    registry.rollback()
    assert registry.path.read_bytes().startswith(before)

"""Kayit defteri kilidi: is parcaciklari ve surecler arasi eszamanli yazma."""

import json
import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from core_engine.ml_engine.registry import ModelRegistry, RegistryError

REPO_ROOT = Path(__file__).resolve().parents[1]


def _run(root: Path, name: str) -> Path:
    run = root / name
    run.mkdir()
    (run / "integrity_manifest.json").write_text(f'{{"run": "{name}"}}', encoding="utf-8")
    return run


def _assert_valid_lines(path: Path, expected: int) -> None:
    lines = path.read_bytes().decode("utf-8").splitlines()
    assert len(lines) == expected
    for line in lines:
        assert json.loads(line)["event"] == "registered"
    assert len(ModelRegistry(path).models()) == expected


def test_concurrent_thread_registers(tmp_path: Path) -> None:
    path = tmp_path / "registry.jsonl"
    runs = [_run(tmp_path, f"run{i}") for i in range(16)]
    errors: list[BaseException] = []

    def work(run: Path) -> None:
        try:
            ModelRegistry(path).register(run)
        except BaseException as error:  # pragma: no cover - hata raporu
            errors.append(error)

    threads = [threading.Thread(target=work, args=(run,)) for run in runs]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    _assert_valid_lines(path, 16)
    assert not (tmp_path / "registry.jsonl.lock").exists()


def test_concurrent_thread_duplicate_register_only_once(tmp_path: Path) -> None:
    path = tmp_path / "registry.jsonl"
    run = _run(tmp_path, "same")
    results: list[str] = []

    def work() -> None:
        try:
            ModelRegistry(path).register(run)
            results.append("ok")
        except RegistryError:
            results.append("dup")

    threads = [threading.Thread(target=work) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert results.count("ok") == 1
    _assert_valid_lines(path, 1)


_CHILD = """
import sys
from pathlib import Path
from core_engine.ml_engine.registry import ModelRegistry
registry = ModelRegistry(Path(sys.argv[1]), lock_timeout=60)
for run in sys.argv[2:]:
    registry.register(Path(run))
"""


def test_concurrent_process_registers(tmp_path: Path) -> None:
    path = tmp_path / "registry.jsonl"
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(
        [str(REPO_ROOT), os.environ.get("PYTHONPATH", "")]
    )}
    procs = []
    for p in range(4):
        runs = [str(_run(tmp_path, f"p{p}r{i}")) for i in range(5)]
        procs.append(
            subprocess.Popen(
                [sys.executable, "-c", _CHILD, str(path), *runs], env=env
            )
        )
    for proc in procs:
        assert proc.wait(timeout=120) == 0
    _assert_valid_lines(path, 20)
    assert not (tmp_path / "registry.jsonl.lock").exists()


def test_held_lock_times_out(tmp_path: Path) -> None:
    path = tmp_path / "registry.jsonl"
    lock = tmp_path / "registry.jsonl.lock"
    lock.write_text("999", encoding="utf-8")
    registry = ModelRegistry(path, lock_timeout=0.2)
    with pytest.raises(RegistryError, match="elle silinebilir"):
        registry.register(_run(tmp_path, "a"))
    assert lock.exists()  # baskasinin kilidine dokunulmaz
    assert not path.exists()


def test_lock_removed_after_exception(tmp_path: Path) -> None:
    path = tmp_path / "registry.jsonl"
    registry = ModelRegistry(path)
    run = _run(tmp_path, "a")
    registry.register(run)
    with pytest.raises(RegistryError):
        registry.register(run)
    with pytest.raises(RegistryError):
        registry.promote("0" * 64)
    assert not (tmp_path / "registry.jsonl.lock").exists()
    registry.promote(registry.active() or next(iter(registry.models())))
    assert registry.active() is not None

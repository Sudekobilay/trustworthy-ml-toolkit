"""Benchmark runner.

``python -m benchmarks.run --rows 100000 1000000 --out DIR --seed 0``

Each (size, step, repeat) runs in a fresh subprocess so peak memory is per
step. Results go to a new ``results_<UTC timestamp>.json`` in ``--out``;
existing files are never overwritten.
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from benchmarks.steps import STEPS

REPO = Path(__file__).resolve().parents[1]


def _child(args: list[str], timeout: float | None) -> dict[str, object]:
    proc = subprocess.run(
        [sys.executable, "-m", "benchmarks.steps", *args],
        cwd=REPO, capture_output=True, text=True, timeout=timeout, check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"step {args[0]} failed:\n{proc.stderr[-2000:]}")
    return json.loads(proc.stdout.strip().splitlines()[-1])


def _summary(samples: list[dict[str, object]]) -> dict[str, object]:
    first = dict(samples[0])
    if "skipped" in first:
        return first
    for key in ("wall_s", "cpu_s", "rows_per_s", "peak_rss_bytes"):
        values = [s[key] for s in samples if s.get(key) is not None]
        first[key] = statistics.median(values) if values else None  # type: ignore[type-var]
    first["wall_s_all"] = [s["wall_s"] for s in samples]
    first["repeats"] = len(samples)
    return first


def new_results_path(out: Path) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = out / f"results_{stamp}.json"
    n = 1
    while path.exists():
        path = out / f"results_{stamp}_{n}.json"
        n += 1
    return path


def run(
    rows: list[int], out: Path, seed: int = 0, steps: list[str] | None = None,
    repeats: int = 3, timeout: float | None = None,
) -> Path:
    from core_engine.ml_engine.environment import environment_info

    out.mkdir(parents=True, exist_ok=True)
    work = out / "work"
    steps = list(steps or STEPS)
    env = environment_info(REPO)
    env["cpu_count"] = __import__("os").cpu_count()
    results: dict[str, object] = {
        "format_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": seed, "repeats": repeats, "steps": steps,
        "environment": env, "git_commit": env.get("git_commit"),
        "sizes": [],
    }
    for n in rows:
        t0 = time.perf_counter()
        setup = _child(["prepare", "--rows", str(n), "--work", str(work),
                        "--seed", str(seed)], timeout)
        entry: dict[str, object] = {"rows": n, "setup_s": setup["setup_s"],
                                    "steps": {}}
        for step in steps:
            samples = [
                _child([step, "--rows", str(n), "--work", str(work),
                        "--seed", str(seed)], timeout)
                for _ in range(repeats)
            ]
            entry["steps"][step] = _summary(samples)  # type: ignore[index]
        entry["total_s"] = time.perf_counter() - t0
        results["sizes"].append(entry)  # type: ignore[attr-defined]
        print(f"rows={n} done in {entry['total_s']:.1f}s", file=sys.stderr)
    path = new_results_path(out)
    with path.open("x", encoding="utf-8") as handle:  # never overwrite
        json.dump(results, handle, indent=2)
        handle.write("\n")
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", nargs="+", choices=STEPS)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=None,
                        help="per-subprocess timeout in seconds")
    args = parser.parse_args(argv)
    if args.repeats < 1 or any(r < 1 for r in args.rows):
        parser.error("--rows and --repeats must be positive")
    print(run(args.rows, args.out, args.seed, args.steps, args.repeats,
              args.timeout))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

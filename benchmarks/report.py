"""Render a benchmark results JSON as Markdown: ``python -m benchmarks.report FILE``."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _num(value: object, fmt: str) -> str:
    return "n/a" if value is None else format(value, fmt)


def _mib(value: object) -> str:
    return "n/a" if value is None else f"{float(value) / 2**20:.1f}"  # type: ignore[arg-type]


def render(results: dict) -> str:
    env = results.get("environment", {})
    lines = [
        f"Commit `{results.get('git_commit')}`, Python {env.get('python')}, "
        f"{env.get('platform')}, {env.get('cpu_count')} CPUs; "
        f"median of {results.get('repeats')} runs, seed {results.get('seed')}.",
        "",
        "| Rows | Step | Wall (s) | Rows/s | CPU (s) | Peak RSS (MiB) "
        "| Input (MiB) | Output (MiB) |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for size in results.get("sizes", []):
        for step, m in size.get("steps", {}).items():
            if "skipped" in m:
                lines.append(f"| {size['rows']:,} | {step} | skipped: "
                             f"{m['skipped']} | | | | | |")
                continue
            lines.append(
                f"| {size['rows']:,} | {step} | {_num(m.get('wall_s'), '.3f')} "
                f"| {_num(m.get('rows_per_s'), ',.0f')} "
                f"| {_num(m.get('cpu_s'), '.2f')} "
                f"| {_mib(m.get('peak_rss_bytes'))} "
                f"| {_mib(m.get('input_bytes'))} | {_mib(m.get('output_bytes'))} |"
            )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args(argv)
    print(render(json.loads(args.results.read_text(encoding="utf-8"))), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

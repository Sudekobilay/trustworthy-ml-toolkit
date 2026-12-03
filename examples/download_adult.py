"""Download UCI Adult (adult.data), verify its SHA-256 and write a clean CSV.

    python examples/download_adult.py --out data/adult --sha256 <hex>

The expected SHA-256 must be pinned by the caller (``--sha256`` or the
``ADULT_SHA256`` environment variable); the script fails closed without it.
To obtain the value once, run with ``--print-sha256`` on a trusted network,
compare it with an independent source, then pin it.

Output: ``<out>/adult.data`` (raw, verified) and ``<out>/adult.csv``
(header row, surrounding whitespace removed, blank lines dropped) ready for
``examples/ingest_dataset.py --schema examples/adult_schema.json``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import re
import shutil
import tempfile
import urllib.request
from pathlib import Path

ADULT_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data"
)
ADULT_COLUMNS = [
    "age",
    "workclass",
    "fnlwgt",
    "education",
    "education_num",
    "marital_status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "capital_gain",
    "capital_loss",
    "hours_per_week",
    "native_country",
    "income",
]


class ChecksumError(ValueError):
    """Downloaded file does not match the pinned SHA-256."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_sha256(value: str) -> str:
    value = value.strip().lower()
    if re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError("SHA-256 must be 64 hexadecimal characters.")
    return value


def verify_sha256(path: Path, expected: str) -> str:
    actual = sha256_file(path)
    if actual != normalize_sha256(expected):
        raise ChecksumError(
            f"SHA-256 mismatch for {path.name}: expected {expected}, got {actual}"
        )
    return actual


def download(url: str, destination: Path, timeout: float = 60.0) -> Path:
    """Download to a temporary file next to ``destination``, then move."""
    if not url.startswith("https://"):
        raise ValueError("Only https:// URLs are allowed.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".part", dir=destination.parent
    )
    try:
        with os.fdopen(handle, "wb") as output:
            with urllib.request.urlopen(url, timeout=timeout) as response:  # noqa: S310
                shutil.copyfileobj(response, output)
        os.replace(temporary, destination)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return destination


def convert_adult(raw_path: Path, csv_path: Path) -> int:
    """Raw comma+space separated Adult rows -> CSV with header; returns rows.

    A trailing ``.`` on the label (as in ``adult.test``) is removed.
    """
    rows = 0
    with raw_path.open("r", encoding="utf-8", newline="") as source, csv_path.open(
        "w", encoding="utf-8", newline=""
    ) as target:
        writer = csv.writer(target, lineterminator="\n")
        writer.writerow(ADULT_COLUMNS)
        for line_number, row in enumerate(csv.reader(source), start=1):
            values = [value.strip() for value in row]
            if not any(values):
                continue
            if len(values) == 1 and values[0].startswith("|"):
                continue  # adult.test header comment
            if len(values) != len(ADULT_COLUMNS):
                raise ValueError(
                    f"Line {line_number}: expected {len(ADULT_COLUMNS)} fields, "
                    f"got {len(values)}."
                )
            values[-1] = values[-1].rstrip(".")
            writer.writerow(values)
            rows += 1
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--url", default=ADULT_URL)
    parser.add_argument("--sha256", default=os.environ.get("ADULT_SHA256"))
    parser.add_argument(
        "--print-sha256",
        action="store_true",
        help="Download and print the SHA-256 only; writes no CSV.",
    )
    parser.add_argument(
        "--raw",
        type=Path,
        help="Use an already downloaded adult.data instead of the network.",
    )
    args = parser.parse_args(argv)

    if not args.print_sha256 and not args.sha256:
        print("Error: pin the expected SHA-256 with --sha256 or ADULT_SHA256.")
        return 2

    args.out.mkdir(parents=True, exist_ok=True)
    raw_path = args.out / "adult.data"
    if args.raw is not None:
        if args.raw.resolve() != raw_path.resolve():
            shutil.copyfile(args.raw, raw_path)
    else:
        download(args.url, raw_path)

    if args.print_sha256:
        print(sha256_file(raw_path))
        return 0

    try:
        verify_sha256(raw_path, args.sha256)
    except (ChecksumError, ValueError) as error:
        raw_path.unlink(missing_ok=True)
        print(f"Error: {error}")
        return 1

    rows = convert_adult(raw_path, args.out / "adult.csv")
    print(f"SHA-256 verified. Wrote {args.out / 'adult.csv'} ({rows} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

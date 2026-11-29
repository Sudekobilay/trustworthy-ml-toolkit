"""Yerel artifact manifesti oluşturma ve doğrulama örneği."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from core_engine.security.integrity import build_manifest, verify_manifest

FILE_SETS = {
    "mlp": ["model_state.pt", "preprocessing.json", "report.json"],
    "comparison": [
        "logistic_state.pt",
        "preprocessing.json",
        "comparison.json",
    ],
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["create", "verify"])
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--kind", choices=FILE_SETS, required=True)
    args = parser.parse_args()

    names = FILE_SETS[args.kind]
    manifest_path = args.directory / "integrity_manifest.json"

    if args.action == "create":
        manifest = build_manifest(args.directory, names)

        # Var olan referansın yanlışlıkla üzerine yazılmaz.
        with manifest_path.open("x", encoding="utf-8") as handle:
            json.dump(manifest, handle, indent=2)
            handle.write("\n")

        print("Manifest oluşturuldu:", manifest_path)
        print("Mevcut dosyalar referans alındı.")

    with manifest_path.open(encoding="utf-8") as handle:
        manifest = json.load(handle)

    verify_manifest(
        args.directory,
        manifest,
        expected_files=names,
    )

    for name in names:
        print("Özet eşleşti:", name)

    print("Dosya bütünlük kontrolü: BAŞARILI")


if __name__ == "__main__":
    main()
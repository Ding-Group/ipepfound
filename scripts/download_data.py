#!/usr/bin/env python3
"""Download selected dataset files from the iPepFound Zenodo record."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.download_weights import (
    REPO_ROOT, SHARED, TASKS, _human, _record_id, download,
    fetch_manifest,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="list available dataset files")
    parser.add_argument("--file", action="append", default=[], help="exact filename; repeatable")
    parser.add_argument("--dest", type=Path, default=REPO_ROOT / "data")
    args = parser.parse_args()
    if not args.list and not args.file:
        parser.error("pass --list or --file")
    assets = set(SHARED).union(*(set(files) for files in TASKS.values()))
    manifest = fetch_manifest(_record_id())
    datasets = {name: meta for name, meta in manifest.items()
                if name not in assets
                and name.endswith((".csv", ".parquet", ".h5"))}
    if args.list:
        for name, meta in sorted(datasets.items()):
            print(f"{name:36s} {_human(meta['size']):>10s}")
        return
    unknown = set(args.file) - datasets.keys()
    if unknown:
        parser.error("dataset files not on the record: " + ", ".join(sorted(unknown)))
    args.dest.mkdir(parents=True, exist_ok=True)
    for name in dict.fromkeys(args.file):
        download(name, datasets[name], args.dest, expected_sha=None)
    print(f"Saved datasets to {args.dest}")


if __name__ == "__main__":
    main()

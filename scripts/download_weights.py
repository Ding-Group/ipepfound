#!/usr/bin/env python3
"""Download and verify the iPepFound model bundle from Zenodo."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import NoReturn

ZENODO_RECORD = "25398866"

ZENODO_API = "https://zenodo.org/api/records/{record}"
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DEST = REPO_ROOT / "weights"
CHECKSUM_FILE = Path(__file__).resolve().with_name("CHECKSUMS.sha256")

BACKBONE = ["ipepfound_backbone.pt", "ipepfound_backbone.yaml"]

ALLELE_TABLE = ["MHC_pseudo.dat"]

SHARED = BACKBONE + ALLELE_TABLE
TASKS: dict[str, list[str]] = {
    "ap":   ["ipepfound_ap.pt"],
    "bd":   [f"ipepfound_bd_{i}.pt" for i in range(1, 5)],
    "imm":  [f"ipepfound_imm_{i}.pt" for i in range(1, 6)],
    "clv":  [f"ipepfound_clv_{i}.pt" for i in range(1, 3)],
    "stab": [f"ipepfound_stab_s1_{i}.pt" for i in range(1, 10)],
    # The FiLM heads also need the two first-stage checkpoints they sit on.
    "stab-iedb": ([f"ipepfound_stab_s2_{i}.pt" for i in range(1, 9)]
                  + ["ipepfound_stab_s1_2.pt", "ipepfound_stab_s1_9.pt"]),
    "tap":  ["ipepfound_tap.pkl"],
    "bd-bonsack":  [f"ipepfound_bd_clv_{i}.pt" for i in range(1, 6)],
}

CHUNK = 1 << 20  # 1 MiB


def _die(msg: str) -> NoReturn:
    sys.stdout.flush()
    print(f"error: {msg}", file=sys.stderr)
    raise SystemExit(1)


def _record_id() -> str:
    return os.environ.get("IPEPFOUND_ZENODO_RECORD", "").strip() or ZENODO_RECORD


def fetch_manifest(record: str) -> dict[str, dict]:
    """Return {filename: {size, md5, url}} from the Zenodo REST API."""
    url = ZENODO_API.format(record=record)
    try:
        with urllib.request.urlopen(url, timeout=60) as resp:
            payload = json.load(resp)
    except urllib.error.HTTPError as exc:
        _die(f"Zenodo returned HTTP {exc.code} for {url}. Is the record id right and public?")
    except urllib.error.URLError as exc:
        _die(f"could not reach Zenodo ({exc.reason}).")

    entries = payload.get("files") or []
    if not entries:
        _die(f"record {record} lists no files.")

    out: dict[str, dict] = {}
    for item in entries:
        key = item.get("key")
        if not isinstance(key, str) or key in ("", ".", "..") or "/" in key or "\\" in key:
            _die(f"record {record} contains an unsafe filename: {key!r}")
        checksum = item.get("checksum")
        if not isinstance(checksum, str) or not re.fullmatch(r"md5:[0-9a-fA-F]{32}", checksum):
            _die(f"record {record} has no valid MD5 checksum for {key}")
        md5 = checksum[4:].lower()
        size = item.get("size")
        if type(size) is not int or size < 0:
            _die(f"record {record} has no valid file size for {key}")
        link = (item.get("links") or {}).get("self")
        if not link:
            link = f"https://zenodo.org/records/{record}/files/{key}?download=1"
        out[key] = {"size": size, "md5": md5, "url": link}
    return out


def _digest(path: Path, algo: str) -> str:
    h = hashlib.new(algo)
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def parse_sha256(contents: str) -> dict[str, str]:
    """Read a standard sha256sum manifest, keyed by filename."""
    table = {}
    for line in contents.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = line.split()
        if len(parts) == 2:
            table[Path(parts[1].lstrip("*")).name] = parts[0].lower()
    return table


def _load_sha256() -> dict[str, str]:
    return parse_sha256(CHECKSUM_FILE.read_text()) if CHECKSUM_FILE.exists() else {}


def check_release(available: dict, wanted: list[str], pinned: dict[str, str]) -> None:
    """Require local hashes and cross-check a remote manifest if provided."""
    if any(name not in pinned for name in wanted):
        _die("the local checksum manifest does not cover the requested model assets")
    if "CHECKSUMS.sha256" not in available:
        return  # verify() still checks each file against its pinned SHA-256.
    try:
        with urllib.request.urlopen(available["CHECKSUMS.sha256"]["url"], timeout=60) as response:
            remote = parse_sha256(response.read().decode("utf-8"))
    except (urllib.error.URLError, UnicodeError) as exc:
        _die(f"could not read the record's checksum manifest: {exc}")
    mismatched = [name for name in wanted if remote.get(name) != pinned[name]]
    if mismatched:
        _die("the Zenodo record does not match this release: " + ", ".join(mismatched)
             + "\n  Use a release that matches the record, or set IPEPFOUND_ZENODO_RECORD.")


def _human(n: int | None) -> str:
    if not n:
        return "?"
    val = float(n)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if val < 1024 or unit == "GiB":
            return f"{val:.1f} {unit}"
        val /= 1024
    return f"{val:.1f} GiB"


def download(name: str, meta: dict, dest: Path, expected_sha: str | None) -> None:
    target = dest / name
    size = meta.get("size")

    if target.exists():
        if verify(target, meta, expected_sha, quiet=True):
            print(f"  [ok]   {name} already present and verified")
            return
        print(f"  [warn] {name} present but failed verification; re-downloading")
        target.unlink()

    part = target.with_suffix(target.suffix + ".part")
    have = part.stat().st_size if part.exists() else 0
    if have and have == size and verify(part, meta, expected_sha, quiet=True):
        part.replace(target)
        print(f"  [ok]   {name} recovered and verified")
        return
    if have and size is not None and have >= size:
        part.unlink()
        have = 0

    req = urllib.request.Request(meta["url"])
    mode = "wb"
    if have:
        req.add_header("Range", f"bytes={have}-")
        mode = "ab"

    print(f"  [get]  {name} ({_human(size)})" + (f", resuming at {_human(have)}" if have else ""))
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            if have and resp.status == 200:
                # Server ignored the Range header; start over rather than corrupt the file.
                mode, have = "wb", 0
            done = have
            with part.open(mode) as fh:
                while True:
                    block = resp.read(CHUNK)
                    if not block:
                        break
                    fh.write(block)
                    done += len(block)
                    if size:
                        pct = 100.0 * done / size
                        print(f"\r         {pct:5.1f}%  {_human(done)}", end="", flush=True)
            if size:
                print()
    except urllib.error.HTTPError as exc:
        _die(f"HTTP {exc.code} downloading {name}")
    except urllib.error.URLError as exc:
        _die(f"transfer failed for {name}: {exc.reason}")

    part.rename(target)
    if not verify(target, meta, expected_sha):
        bad = target.with_suffix(target.suffix + ".bad")
        target.rename(bad)
        _die(f"{name} failed verification after download; left at {bad.name}. Retry.")
    print(f"  [ok]   {name} verified")


def verify(path: Path, meta: dict, expected_sha: str | None, quiet: bool = False) -> bool:
    size = meta.get("size")
    if size is not None and path.stat().st_size != size:
        if not quiet:
            print(f"         size mismatch: {path.stat().st_size} != {size}")
        return False
    md5_expected = meta.get("md5")
    if md5_expected:
        actual = _digest(path, "md5")
        if actual != md5_expected:
            if not quiet:
                print(f"         MD5 mismatch (Zenodo): {actual} != {md5_expected}")
            return False
    if expected_sha:
        actual = _digest(path, "sha256")
        if actual != expected_sha:
            if not quiet:
                print(f"         SHA-256 mismatch (manifest): {actual} != {expected_sha}")
            return False
    elif not quiet:
        print(f"         note: no SHA-256 on record for {path.name}; checked MD5 and size only")
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", action="append", default=[], type=lambda value: value.replace("_", "-"),
                    choices=sorted(TASKS), help=f"one of: {', '.join(sorted(TASKS))} (repeatable)")
    ap.add_argument("--all", action="store_true", help="all model assets (excludes datasets)")
    ap.add_argument("--list", action="store_true", help="show the record contents and exit")
    ap.add_argument("--dest", type=Path, default=DEFAULT_DEST, help="target directory")
    ap.add_argument("--verify-only", action="store_true",
                    help="check what is already on disk; download nothing")
    args = ap.parse_args()

    record = _record_id()
    available = fetch_manifest(record)
    sha_table = _load_sha256()

    if args.list:
        print(f"Zenodo record {record}: {len(available)} file(s)")
        for name, meta in sorted(available.items()):
            tag = "sha256 pinned" if name in sha_table else "md5 only"
            print(f"  {name:36s} {_human(meta['size']):>10s}   {tag}")
        print("\ntasks:")
        for task, files in sorted(TASKS.items()):
            print(f"  {task:14s} -> {', '.join(SHARED + files)}")
        return 0

    if args.all:
        wanted = sorted(set(SHARED).union(*(set(files) for files in TASKS.values())))
    elif args.task:
        unknown = [t for t in args.task if t not in TASKS]
        if unknown:
            _die(f"unknown task(s): {', '.join(unknown)}. Known: {', '.join(sorted(TASKS))}")
        wanted, seen = [], set()
        for name in SHARED + [f for t in args.task for f in TASKS[t]]:
            if name not in seen:
                seen.add(name)
                wanted.append(name)
    else:
        ap.error("pass --task, --all, or --list")

    missing = [n for n in wanted if n not in available]
    if missing:
        _die("these files are not on the record: " + ", ".join(missing)
             + "\n  Run --list to see what is there; the TASKS table may be out of date.")

    check_release(available, wanted, sha_table)
    args.dest.mkdir(parents=True, exist_ok=True)
    print(f"record {record} -> {args.dest}")

    failures = []
    for name in wanted:
        if args.verify_only:
            path = args.dest / name
            if not path.exists():
                print(f"  [--]   {name} not present")
                failures.append(name)
            elif verify(path, available[name], sha_table.get(name)):
                print(f"  [ok]   {name}")
            else:
                print(f"  [BAD]  {name}")
                failures.append(name)
        else:
            download(name, available[name], args.dest, sha_table.get(name))

    if failures:
        print(f"\n{len(failures)} file(s) need attention: {', '.join(failures)}")
        return 1

    print("\nDone. Point the code at these weights with:")
    print(f"  export IPEPFOUND_WEIGHTS={args.dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

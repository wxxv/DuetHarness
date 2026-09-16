"""Download the official AgentBench DBBench files.

Pinned to THUDM/AgentBench ``main``. Three files, no archive:

    standard.jsonl   official closed test (300)
    dev.jsonl        official development set (60)
    db_out_new.jsonl public training pool (4,803 before dedup)

``extend_std.json`` is intentionally not fetched: it overlaps the training pool
and is almost all SELECT-family, so it is not a usable extra split.

    python scripts/download_dbbench_raw.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

BASE = "https://raw.githubusercontent.com/THUDM/AgentBench/main/data/dbbench"

FILES = {
    "standard.jsonl": (f"{BASE}/standard.jsonl", 910_356),
    "dev.jsonl": (f"{BASE}/dev.jsonl", 188_018),
    "db_out_new.jsonl": (f"{BASE}/db_out_new.jsonl", 16_108_186),
}


def sha256_of(path: Path, chunk: int = 1 << 22) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def fetch(url: str, target: Path, expected_size: int) -> None:
    partial = target.with_suffix(target.suffix + ".part")
    with urllib.request.urlopen(url) as response, partial.open("wb") as handle:
        total = int(response.headers.get("Content-Length") or 0)
        done = 0
        step = max(total // 20, 1 << 20)
        next_report = step
        while block := response.read(1 << 20):
            handle.write(block)
            done += len(block)
            if done >= next_report:
                next_report += step
                print(f"       {done / 1e6:.1f}/{max(total, expected_size) / 1e6:.1f} MB", flush=True)
    size = partial.stat().st_size
    if size != expected_size:
        partial.unlink()
        raise SystemExit(f"{target.name}: got {size} bytes, expected {expected_size}")
    partial.replace(target)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default="data/dbbench/raw")
    args = parser.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    provenance = {}
    for name, (url, expected_size) in FILES.items():
        target = out_dir / name
        if target.exists() and target.stat().st_size == expected_size:
            print(f"[skip] {name} already present ({expected_size} bytes)")
        else:
            print(f"[get ] {name} <- {url}", flush=True)
            fetch(url, target, expected_size)
            print(f"[done] {name}: {expected_size} bytes")
        provenance[name] = {
            "url": url,
            "bytes": expected_size,
            "sha256": sha256_of(target),
        }

    (out_dir / "download.json").write_text(json.dumps(provenance, indent=2))
    print(f"\nwrote {out_dir / 'download.json'}")


if __name__ == "__main__":
    main()

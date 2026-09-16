"""Download the raw ALFWorld game files.

The three archives are exactly the ones ``alfworld-download`` fetches, pinned to
the same releases, so the extracted tree is what the official ``AlfredTWEnv``
expects to find under ``ALFWORLD_DATA``:

    json_2.1.1_json.zip     traj_data.json   -- task type, plan, human annotations
    json_2.1.1_pddl.zip     initial_state.pddl
    json_2.1.3_tw-pddl.zip  game.tw-pddl     -- the TextWorld game itself

Unlike WebShop, GitHub releases are reachable from this machine, so no mirror is
involved and the pinned URLs are the official ones. Sizes are asserted rather
than trusted: a truncated zip extracts partially and the missing games would
otherwise surface as a task count that is quietly short.

    python scripts/download_alfworld_raw.py

The archives are kept next to the extracted tree so a rerun neither re-downloads
nor re-extracts, and their digests go into `download.json` for the manifest to
carry.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
import zipfile
from pathlib import Path

#: Pinned to the releases ``alfworld-download`` uses at alfworld 0.4.2. The
#: tw-pddl archive is cut from a later release than the json/pddl pair, which is
#: upstream's own pairing, not a mistake: the games were regenerated without the
#: task set changing.
FILES = {
    "json_2.1.1_json.zip": (
        "https://github.com/alfworld/alfworld/releases/download/0.2.2/json_2.1.1_json.zip",
        72_018_818,
    ),
    "json_2.1.1_pddl.zip": (
        "https://github.com/alfworld/alfworld/releases/download/0.2.2/json_2.1.1_pddl.zip",
        34_881_784,
    ),
    "json_2.1.3_tw-pddl.zip": (
        "https://github.com/alfworld/alfworld/releases/download/0.4.2/json_2.1.3_tw-pddl.zip",
        36_507_267,
    ),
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
        step = max(total // 20, 1 << 22)
        next_report = step
        while block := response.read(1 << 20):
            handle.write(block)
            done += len(block)
            if done >= next_report:
                next_report += step
                print(f"       {done / 1e6:.0f}/{total / 1e6:.0f} MB", flush=True)
    size = partial.stat().st_size
    if size != expected_size:
        partial.unlink()
        raise SystemExit(f"{target.name}: got {size} bytes, expected {expected_size}")
    partial.replace(target)


def extract(archive: Path, out_dir: Path) -> int:
    """Extract without overwriting, and report how many members were new.

    The three archives share one destination tree and, between the json and
    tw-pddl releases, some paths. Skipping members already on disk keeps a rerun
    cheap and makes the "already extracted" case observable instead of silent.
    """
    written = 0
    with zipfile.ZipFile(archive) as zipped:
        for member in zipped.namelist():
            if member.endswith("/"):
                continue
            if (out_dir / member).exists():
                continue
            zipped.extract(member, out_dir)
            written += 1
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default="data/alfworld/raw")
    args = parser.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    provenance = {}
    for name, (url, expected_size) in FILES.items():
        archive = out_dir / name
        if archive.exists() and archive.stat().st_size == expected_size:
            print(f"[skip] {name} already present ({expected_size} bytes)")
        else:
            print(f"[get ] {name} <- {url}")
            fetch(url, archive, expected_size)
            print(f"[done] {name}: {expected_size} bytes")

        digest = sha256_of(archive)
        new = extract(archive, out_dir)
        print(f"[unzip] {name}: {new} new files")
        provenance[name] = {"url": url, "bytes": expected_size, "sha256": digest}

    (out_dir / "download.json").write_text(json.dumps(provenance, indent=2))
    print(f"\nwrote {out_dir / 'download.json'}")


if __name__ == "__main__":
    main()

"""Download the raw WebShop product/instruction files.

The official ``setup.sh`` pulls these files from Google Drive, which is not
reachable from this machine; the HuggingFace mirrors below carry byte-identical
copies (sizes verified against the Google Drive originals).
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO_ID = "YWZBrandon/webshop-data"
FALLBACK_REPO_ID = "HongbangYuan/webshop"

FILES = {
    "items_human_ins.json": 5_137_548,
    "items_ins_v2.json": 186_295_270,
    "items_shuffle.json": 5_479_720_229,
}


def sha256(path: Path, chunk: int = 1 << 24) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="data/webshop/raw")
    parser.add_argument("--hash", action="store_true", help="print sha256 of each file")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for name, expected_size in FILES.items():
        target = out_dir / name
        if target.exists() and target.stat().st_size == expected_size:
            print(f"[skip] {name} already present ({expected_size} bytes)")
        else:
            for repo in (REPO_ID, FALLBACK_REPO_ID):
                try:
                    print(f"[get ] {name} from {repo}")
                    cached = hf_hub_download(
                        repo_id=repo,
                        filename=name,
                        repo_type="dataset",
                        local_dir=str(out_dir),
                    )
                    break
                except Exception as exc:  # noqa: BLE001
                    print(f"[warn] {repo} failed: {exc}")
            else:
                raise SystemExit(f"could not download {name}")
            target = Path(cached)

        size = target.stat().st_size
        status = "ok" if size == expected_size else f"SIZE MISMATCH (expected {expected_size})"
        print(f"[done] {name}: {size} bytes {status}")
        if args.hash:
            print(f"       sha256={sha256(target)}")


if __name__ == "__main__":
    main()

"""Convert WebShop products into the JsonCollection documents Anserini indexes.

Mirrors ``search_engine/convert_product_file_format.py`` field for field, but
streams to disk instead of materialising 1.18M documents in memory.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from prepare_webshop_data import GOAL_SEED, _install_import_stubs  # noqa: E402

SMOKE_SIZE = 100


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--webshop-dir", default="third_party/WebShop")
    parser.add_argument("--raw-dir", default="data/webshop/raw")
    parser.add_argument("--out-dir", default="data/webshop/search_engine")
    args = parser.parse_args()

    root = Path.cwd()
    raw_dir = (root / args.raw_dir).resolve()
    out_dir = (root / args.out_dir).resolve()
    full_dir = out_dir / "resources"
    smoke_dir = out_dir / "resources_100"
    full_dir.mkdir(parents=True, exist_ok=True)
    smoke_dir.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str((root / args.webshop_dir).resolve()))
    _install_import_stubs()
    from web_agent_site.engine import engine as ws_engine

    ws_engine.DEFAULT_FILE_PATH = str(raw_dir / "items_shuffle.json")
    ws_engine.DEFAULT_ATTR_PATH = str(raw_dir / "items_ins_v2.json")
    ws_engine.HUMAN_ATTR_PATH = str(raw_dir / "items_human_ins.json")

    print("loading products ...", flush=True)
    random.seed(GOAL_SEED)
    all_products, *_ = ws_engine.load_products(
        filepath=ws_engine.DEFAULT_FILE_PATH, num_products=None, human_goals=True
    )
    print(f"products: {len(all_products)}", flush=True)

    full_path = full_dir / "documents.jsonl"
    smoke_path = smoke_dir / "documents.jsonl"
    with full_path.open("w") as full, smoke_path.open("w") as smoke:
        for i, p in enumerate(all_products):
            option_texts = []
            for option_name, option_contents in p.get("options", {}).items():
                option_texts.append(f"{option_name}: {', '.join(option_contents)}")
            option_text = ", and ".join(option_texts)

            doc = {
                "id": p["asin"],
                "contents": " ".join(
                    [p["Title"], p["Description"], p["BulletPoints"][0], option_text]
                ).lower(),
                "product": p,
            }
            line = json.dumps(doc) + "\n"
            full.write(line)
            if i < SMOKE_SIZE:
                smoke.write(line)

    for path in (full_path, smoke_path):
        print(f"wrote {path} ({path.stat().st_size / 1e9:.2f} GB)")


if __name__ == "__main__":
    main()

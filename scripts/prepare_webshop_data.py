"""Freeze the WebShop task set and build the DuetHarness data partitions.

The goal list is produced with the official WebShop code path
(``load_products`` -> ``get_human_goals`` -> ``random.seed(233); shuffle``) so
that goal index ``i`` here is the same task the official environment serves at
index ``i``.  Official split boundaries follow ``baseline_models/env.py``:

    test  = [0, 500)      dev = [500, 1500)      train = [1500, N)

The official train pool is then partitioned into the DuetHarness cold-start SFT
partition and the online RL partition with the pre-registered seed 20260603.

Two steps of the official pipeline draw from the global RNG without seeding it:
``generate_product_prices`` samples a price for every product listed with a
price range, and ``get_human_goals`` samples the goal's price ceiling from that
price.  The ceiling is part of the instruction text and the reward
(``r_price = price <= goal['price_upper']``), so an unseeded run pairs a frozen
goal with a different price at rollout time.  We therefore seed the RNG before
loading products and freeze both the goals and the product prices; the official
``seed(233) + shuffle`` is still applied verbatim, so goal ordering is unchanged.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import types
from pathlib import Path

GOAL_SEED = 233
PARTITION_SEED = 20260603
TEST_END = 500
DEV_END = 1500


def _install_import_stubs() -> None:
    """Stub the search-engine / web-server imports pulled in by engine.py.

    Neither ``load_products`` nor ``get_human_goals`` touches Lucene or Flask,
    but ``web_agent_site.engine.engine`` imports them at module level and
    pyserini additionally requires a JVM.
    """
    if "pyserini.search.lucene" not in sys.modules:
        pyserini = types.ModuleType("pyserini")
        search = types.ModuleType("pyserini.search")
        lucene = types.ModuleType("pyserini.search.lucene")
        lucene.LuceneSearcher = object
        search.lucene = lucene
        pyserini.search = search
        sys.modules.update(
            {
                "pyserini": pyserini,
                "pyserini.search": search,
                "pyserini.search.lucene": lucene,
            }
        )
    if "flask" not in sys.modules:
        try:
            import flask  # noqa: F401
        except ImportError:
            flask = types.ModuleType("flask")
            flask.render_template_string = lambda *a, **k: ""
            sys.modules["flask"] = flask


def load_cached_goals(path: Path) -> list[dict]:
    goals = []
    with path.open() as handle:
        for i, line in enumerate(handle):
            goal = json.loads(line)
            assert goal.pop("goal_index") == i, "cached goals.jsonl is not in official order"
            goals.append(goal)
    return goals


def build_goals(webshop_dir: Path, raw_dir: Path) -> tuple[list[dict], dict[str, float]]:
    sys.path.insert(0, str(webshop_dir))
    _install_import_stubs()

    from web_agent_site.engine import engine as ws_engine

    ws_engine.DEFAULT_FILE_PATH = str(raw_dir / "items_shuffle.json")
    ws_engine.DEFAULT_ATTR_PATH = str(raw_dir / "items_ins_v2.json")
    ws_engine.HUMAN_ATTR_PATH = str(raw_dir / "items_human_ins.json")

    from web_agent_site.engine.goal import get_goals

    print("[1/3] loading products (5.5 GB json, takes a few minutes) ...", flush=True)
    random.seed(GOAL_SEED)  # makes generate_product_prices deterministic
    all_products, _product_item_dict, product_prices, _ = ws_engine.load_products(
        filepath=ws_engine.DEFAULT_FILE_PATH,
        num_products=None,
        human_goals=True,
    )
    print(f"      products: {len(all_products)}", flush=True)

    print("[2/3] generating human goals ...", flush=True)
    goals = get_goals(all_products, product_prices, human_goals=True)

    # Official ordering: goals are shuffled with a freshly seeded RNG.
    random.seed(GOAL_SEED)
    random.shuffle(goals)
    print(f"      goals: {len(goals)}", flush=True)
    return goals, product_prices


def partition(train_indices: list[int], n_sft: int) -> tuple[list[int], list[int]]:
    shuffled = list(train_indices)
    random.Random(PARTITION_SEED).shuffle(shuffled)
    return sorted(shuffled[:n_sft]), sorted(shuffled[n_sft:])


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1 << 22):
            digest.update(block)
    return digest.hexdigest()


def write_split(
    out_dir: Path, name: str, indices: list[int], goals: list[dict], description: str
) -> dict:
    index_path = out_dir / f"{name}.json"
    record_path = out_dir / f"{name}.jsonl"

    index_path.write_text(
        json.dumps(
            {
                "split": name,
                "description": description,
                "goal_seed": GOAL_SEED,
                "partition_seed": PARTITION_SEED,
                "count": len(indices),
                "goal_indices": indices,
            },
            indent=2,
        )
    )
    with record_path.open("w") as handle:
        for i in indices:
            record = dict(goals[i])
            record["goal_index"] = i
            record["split"] = name
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    return {
        "count": len(indices),
        "index_file": index_path.name,
        "record_file": record_path.name,
        "index_sha256": sha256_of(index_path),
        "records_sha256": sha256_of(record_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--webshop-dir", default="third_party/WebShop")
    parser.add_argument("--raw-dir", default="data/webshop/raw")
    parser.add_argument("--out-dir", default="data/webshop")
    parser.add_argument(
        "--regenerate-goals",
        action="store_true",
        help="rebuild goals.jsonl from the raw product files instead of reusing it",
    )
    args = parser.parse_args()

    root = Path.cwd()
    raw_dir = (root / args.raw_dir).resolve()
    out_dir = (root / args.out_dir).resolve()
    processed_dir = out_dir / "processed"
    splits_dir = out_dir / "splits"
    processed_dir.mkdir(parents=True, exist_ok=True)
    splits_dir.mkdir(parents=True, exist_ok=True)

    goals_path = processed_dir / "goals.jsonl"
    prices_path = processed_dir / "product_prices.json"
    if goals_path.exists() and prices_path.exists() and not args.regenerate_goals:
        print(f"[1/3] reusing frozen goals at {goals_path}", flush=True)
        goals = load_cached_goals(goals_path)
        print(f"      goals: {len(goals)}", flush=True)
    else:
        goals, product_prices = build_goals((root / args.webshop_dir).resolve(), raw_dir)
        with goals_path.open("w") as handle:
            for i, goal in enumerate(goals):
                record = dict(goal)
                record["goal_index"] = i
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        prices_path.write_text(json.dumps(product_prices))
    n_goals = len(goals)

    print("[3/3] writing splits ...", flush=True)
    test = list(range(0, TEST_END))
    dev = list(range(TEST_END, DEV_END))
    train = list(range(DEV_END, n_goals))
    n_sft = len(train) // 2
    sft, rl = partition(train, n_sft)

    assert set(sft) | set(rl) == set(train)
    assert not set(sft) & set(rl)
    assert len({*test, *dev, *train}) == n_goals

    manifest = {
        "dataset": "WebShop (human goals, full product set)",
        "raw_files": {
            p.name: {"bytes": p.stat().st_size} for p in sorted(raw_dir.glob("*.json"))
        },
        "goal_seed": GOAL_SEED,
        "partition_seed": PARTITION_SEED,
        "num_goals": n_goals,
        "official_boundaries": {
            "test": [0, TEST_END],
            "dev": [TEST_END, DEV_END],
            "train": [DEV_END, n_goals],
        },
        "goals_file": {
            "path": str(goals_path.relative_to(out_dir)),
            "sha256": sha256_of(goals_path),
        },
        "product_prices_file": {
            "path": str(prices_path.relative_to(out_dir)),
            "sha256": sha256_of(prices_path),
        },
        "splits": {},
    }

    specs = [
        ("test", test, "official held-out test, closed evaluation only"),
        ("dev", dev, "official development/validation, checkpoint selection"),
        ("train", train, "official train pool"),
        ("train_sft", sft, "cold-start SFT partition (policy + editor demonstrations)"),
        ("train_rl", rl, "online RL partition, Phase-E and Phase-P"),
    ]
    for name, indices, description in specs:
        manifest["splits"][name] = write_split(splits_dir, name, indices, goals, description)

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    print()
    for name, indices, description in specs:
        print(f"  {name:10s} {len(indices):6d}  {description}")
    print(f"\nmanifest -> {out_dir / 'manifest.json'}")


if __name__ == "__main__":
    main()

"""Independently re-check the frozen WebShop task set and its partitions.

Run after ``prepare_webshop_data.py`` (or after moving the data) to confirm the
splits still satisfy the pre-registered protocol.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

GOAL_SEED = 233
PARTITION_SEED = 20260603
EXPECTED = {
    "num_goals": 12087,
    "test": 500,
    "dev": 1000,
    "train": 10587,
    "train_sft": 5293,
    "train_rl": 5294,
}


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1 << 22):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/webshop")
    args = parser.parse_args()

    data_dir = Path(args.data_dir).resolve()
    splits_dir = data_dir / "splits"
    manifest = json.loads((data_dir / "manifest.json").read_text())

    checks: list[tuple[str, bool, str]] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        checks.append((name, ok, detail))

    goals_path = data_dir / manifest["goals_file"]["path"]
    goals = [json.loads(line) for line in goals_path.open()]
    check("goals count", len(goals) == EXPECTED["num_goals"], f"{len(goals)}")
    check(
        "goals order intact",
        all(g["goal_index"] == i for i, g in enumerate(goals)),
    )
    check(
        "goals file hash",
        sha256_of(goals_path) == manifest["goals_file"]["sha256"],
    )
    prices_path = data_dir / manifest["product_prices_file"]["path"]
    check(
        "product prices hash",
        sha256_of(prices_path) == manifest["product_prices_file"]["sha256"],
    )
    prices = json.loads(prices_path.read_text())
    check(
        "every goal target has a frozen price",
        all(g["asin"] in prices for g in goals),
    )
    check(
        "frozen price respects goal ceiling",
        all(prices[g["asin"]] <= g["price_upper"] for g in goals),
    )
    check("goal seed recorded", manifest["goal_seed"] == GOAL_SEED)
    check("partition seed recorded", manifest["partition_seed"] == PARTITION_SEED)

    indices = {}
    for name in ("test", "dev", "train", "train_sft", "train_rl"):
        payload = json.loads((splits_dir / f"{name}.json").read_text())
        indices[name] = payload["goal_indices"]
        check(f"{name} count", len(indices[name]) == EXPECTED[name], f"{len(indices[name])}")
        check(f"{name} unique", len(set(indices[name])) == len(indices[name]))
        check(
            f"{name} hash",
            sha256_of(splits_dir / f"{name}.json") == manifest["splits"][name]["index_sha256"],
        )
        records = [json.loads(line) for line in (splits_dir / f"{name}.jsonl").open()]
        check(
            f"{name} records match goals",
            [r["goal_index"] for r in records] == indices[name]
            and all(r["instruction_text"] == goals[r["goal_index"]]["instruction_text"] for r in records),
        )

    check("test = [0,500)", indices["test"] == list(range(0, 500)))
    check("dev = [500,1500)", indices["dev"] == list(range(500, 1500)))
    check("train = [1500,N)", indices["train"] == list(range(1500, EXPECTED["num_goals"])))

    test_set, dev_set, train_set = (set(indices[k]) for k in ("test", "dev", "train"))
    sft_set, rl_set = set(indices["train_sft"]), set(indices["train_rl"])
    check("test/dev/train pairwise disjoint", not (test_set & dev_set or test_set & train_set or dev_set & train_set))
    check("test+dev+train cover all goals", len(test_set | dev_set | train_set) == EXPECTED["num_goals"])
    check("sft/rl disjoint", not sft_set & rl_set)
    check("sft+rl == official train", sft_set | rl_set == train_set)
    check("sft/rl do not touch dev or test", not ((sft_set | rl_set) & (dev_set | test_set)))

    shuffled = list(indices["train"])
    random.Random(PARTITION_SEED).shuffle(shuffled)
    n_sft = len(shuffled) // 2
    check("sft partition reproducible", sorted(shuffled[:n_sft]) == indices["train_sft"])
    check("rl partition reproducible", sorted(shuffled[n_sft:]) == indices["train_rl"])

    width = max(len(name) for name, _, _ in checks)
    failed = 0
    for name, ok, detail in checks:
        failed += not ok
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:<{width}}  {detail}")
    print(f"\n{len(checks) - failed}/{len(checks)} checks passed")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()

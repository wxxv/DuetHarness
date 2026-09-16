"""Independently re-check the frozen DBBench partitions.

Replays the official-file load, identity dedup, stratified 140-extra carve and
the SFT/RL shuffle from seed ``20260603``. Also asserts Test / Dev / pool
identities do not overlap, and that valid is 60 official Dev + 140 pool extras.

    python scripts/verify_dbbench_data.py
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from prepare_dbbench_data import (
    PARTITION_SEED,
    VAL_EXTRA_QUOTA,
    attach,
    carve_val_extras,
    dedupe_pool,
    identity_of,
    load_jsonl,
    partition_train,
    sha256_of,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data/dbbench")
    args = parser.parse_args()

    data_dir = Path(args.data_dir).resolve()
    raw_dir = data_dir / "raw"
    splits_dir = data_dir / "splits"
    manifest = json.loads((data_dir / "manifest.json").read_text())

    checks: list[tuple[str, bool, str]] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        checks.append((name, bool(ok), detail))

    official_test = [
        attach(row, origin="test", origin_index=i)
        for i, row in enumerate(load_jsonl(raw_dir / "standard.jsonl"))
    ]
    official_dev = [
        attach(row, origin="dev", origin_index=i)
        for i, row in enumerate(load_jsonl(raw_dir / "dev.jsonl"))
    ]
    pool, dropped = dedupe_pool(load_jsonl(raw_dir / "db_out_new.jsonl"))
    extras, remaining = carve_val_extras(pool, PARTITION_SEED)
    train_ids_replay = [r["task_id"] for r in sorted(remaining, key=lambda r: r["origin_index"])]
    sft_replay, rl_replay = partition_train(train_ids_replay, PARTITION_SEED)
    valid_replay = [r["task_id"] for r in official_dev + extras]

    check("official test count", len(official_test) == 300, str(len(official_test)))
    check("official dev count", len(official_dev) == 60, str(len(official_dev)))
    check("pool duplicates dropped", dropped == manifest["pool_duplicates_dropped"], str(dropped))
    check("pool unique", len(pool) == manifest["pool_unique"], str(len(pool)))
    check("val extras count", len(extras) == 140, str(len(extras)))
    check("partition seed recorded", manifest["partition_seed"] == PARTITION_SEED)
    check("extra quota recorded", manifest["val_composition"]["extra_quota"] == dict(VAL_EXTRA_QUOTA))

    test_ids = {identity_of(r) for r in official_test}
    dev_ids = {identity_of(r) for r in official_dev}
    pool_ids = {identity_of(r) for r in pool}
    check("test ∩ pool empty", not (test_ids & pool_ids))
    check("dev ∩ pool empty", not (dev_ids & pool_ids))
    check("test ∩ dev empty", not (test_ids & dev_ids))

    tasks_path = data_dir / manifest["tasks_file"]["path"]
    tasks = [json.loads(line) for line in tasks_path.open() if line.strip()]
    by_id = {t["task_id"]: t for t in tasks}
    check("tasks count", len(tasks) == manifest["num_tasks"], str(len(tasks)))
    check("tasks file hash", sha256_of(tasks_path) == manifest["tasks_file"]["sha256"])
    check("goal_index is frozen order", all(t["goal_index"] == i for i, t in enumerate(tasks)))
    check("task_id unique", len(by_id) == len(tasks))
    check(
        "every record has instruction_text",
        all((t.get("instruction_text") or "") == (t.get("description") or "") for t in tasks),
    )

    ids: dict[str, list[str]] = {}
    for name in ("test", "valid", "train", "train_sft", "train_rl"):
        payload = json.loads((splits_dir / f"{name}.json").read_text())
        ids[name] = payload["task_ids"]
        check(
            f"{name} count matches manifest",
            len(ids[name]) == manifest["splits"][name]["count"],
            str(len(ids[name])),
        )
        check(f"{name} unique", len(set(ids[name])) == len(ids[name]))
        check(
            f"{name} index hash",
            sha256_of(splits_dir / f"{name}.json") == manifest["splits"][name]["index_sha256"],
        )
        records = [json.loads(line) for line in (splits_dir / f"{name}.jsonl").open() if line.strip()]
        check(
            f"{name} records match index",
            [r["task_id"] for r in records] == ids[name] and all(r["split"] == name for r in records),
        )
        check(
            f"{name} records match tasks.jsonl",
            all(r["instruction_text"] == by_id[r["task_id"]]["instruction_text"] for r in records),
        )

    check("test is official standard order", ids["test"] == [r["task_id"] for r in official_test])
    check("valid replay matches", ids["valid"] == valid_replay)
    check("valid starts with official Dev", ids["valid"][:60] == [r["task_id"] for r in official_dev])
    check("valid extras all from pool", all(tid.startswith("pool/") for tid in ids["valid"][60:]))
    check("sft partition reproducible", ids["train_sft"] == sft_replay)
    check("rl partition reproducible", ids["train_rl"] == rl_replay)

    train, sft, rl, valid, test = (set(ids[k]) for k in ("train", "train_sft", "train_rl", "valid", "test"))
    check("sft/rl disjoint", not sft & rl)
    check("sft+rl == train", sft | rl == train)
    check("train/valid/test pairwise disjoint", not (train & valid or train & test or valid & test))
    check("splits cover the frozen task set", train | valid | test == set(by_id))
    check("train has no official test/dev origin", all(by_id[t]["origin"] == "pool" for t in train))
    check("test origin is test", all(by_id[t]["origin"] == "test" for t in test))

    valid_families = Counter(by_id[t]["operation_family"] for t in ids["valid"])
    check(
        "valid family balance 67/67/66",
        dict(valid_families) == {"SELECT": 67, "INSERT": 67, "UPDATE": 66},
        str(dict(valid_families)),
    )
    test_families = Counter(by_id[t]["operation_family"] for t in ids["test"])
    check(
        "test family balance 100/100/100",
        dict(test_families) == {"SELECT": 100, "INSERT": 100, "UPDATE": 100},
        str(dict(test_families)),
    )

    width = max(len(name) for name, _, _ in checks)
    failed = 0
    for name, ok, detail in checks:
        failed += not ok
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:<{width}}  {detail}")
    print(f"\n{len(checks) - failed}/{len(checks)} checks passed")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()

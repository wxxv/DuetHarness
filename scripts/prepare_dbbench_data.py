"""Freeze the DBBench task set and build the DuetHarness data partitions.

AgentBench only publishes Dev (60) and Test (300). The public training pool is
``db_out_new.jsonl`` (4,803 rows). Official Dev is too small for the §4.1
selection-precision arithmetic that WebShop and ALFWorld run at |val|=200, so
this script keeps the 60 official Dev tasks and carves 140 more from the pool.

    test   = official standard.jsonl (300), closed evaluation only
    valid  = official Dev (60) + 140 pool tasks, checkpoint selection
    train  = remaining unique pool tasks, then 50/50 into train_sft / train_rl

The 140 extras are stratified by operation family (SELECT / INSERT / UPDATE)
so that valid lands at 67 / 67 / 66 — the official Test is a strict 100 / 100 /
100. A uniform draw from the pool would under-represent INSERT (18.7% of the
pool vs 33.3% of Test) and make n* selection noisier on the family that is
already scarcest in training.

Pool rows are first deduplicated by (description, type, source); the 31 extra
copies of an already-seen identity are dropped. Official Test / Dev do not
overlap the pool on that identity, which the verifier re-checks.

SFT / RL use the same pre-registered seed as the other two benchmarks
(``20260603``): shuffle the remaining train identities, take the first half as
SFT. Unlike ALFWorld there is no sibling-directory constraint, so the cut is
exactly on a task.

    python scripts/prepare_dbbench_data.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

PARTITION_SEED = 20260603
MUTATIONS = frozenset({"INSERT", "UPDATE", "DELETE"})
#: extras carved from the pool so official Dev 60 + these 140 = 200.
VAL_EXTRA_QUOTA = (("SELECT", 47), ("INSERT", 47), ("UPDATE", 46))

DESCRIPTIONS = {
    "test": "official AgentBench standard.jsonl; closed evaluation only",
    "valid": "official Dev 60 + 140 stratified pool tasks; checkpoint selection",
    "train": "unique db_out_new.jsonl after removing the 140 valid extras",
    "train_sft": "cold-start SFT partition (editor demonstrations)",
    "train_rl": "online RL partition, Phase-E and Phase-P",
}


def sha256_of(path: Path, chunk: int = 1 << 22) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []
    with path.open() as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def identity_of(record: dict[str, Any]) -> tuple[str, str, str]:
    return (
        record.get("description") or "",
        json.dumps(record.get("type"), sort_keys=True, ensure_ascii=False),
        record.get("source") or "",
    )


def operation_family(record: dict[str, Any]) -> str:
    raw = record.get("type")
    head = raw[0] if isinstance(raw, list) and raw else str(raw or "other")
    return head if head in MUTATIONS else "SELECT"


def attach(record: dict[str, Any], *, origin: str, origin_index: int) -> dict[str, Any]:
    out = dict(record)
    out["origin"] = origin
    out["origin_index"] = origin_index
    out["task_id"] = f"{origin}/{origin_index}"
    out["operation_family"] = operation_family(record)
    out["instruction_text"] = record.get("description") or ""
    return out


def dedupe_pool(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Keep the first occurrence of each identity, in file order."""
    seen: set[tuple[str, str, str]] = set()
    kept: list[dict[str, Any]] = []
    dropped = 0
    for position, row in enumerate(rows):
        origin_index = int(row["index"]) if "index" in row else position
        record = attach(row, origin="pool", origin_index=origin_index)
        key = identity_of(record)
        if key in seen:
            dropped += 1
            continue
        seen.add(key)
        kept.append(record)
    return kept, dropped


def carve_val_extras(pool: list[dict[str, Any]], seed: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return (extras, remaining) with extras stratified by operation family."""
    by_family: dict[str, list[dict[str, Any]]] = {name: [] for name, _ in VAL_EXTRA_QUOTA}
    leftover: list[dict[str, Any]] = []
    for record in pool:
        family = record["operation_family"]
        if family in by_family:
            by_family[family].append(record)
        else:
            leftover.append(record)

    rng = random.Random(seed)
    extras: list[dict[str, Any]] = []
    remaining: list[dict[str, Any]] = list(leftover)
    for family, quota in VAL_EXTRA_QUOTA:
        group = list(by_family[family])
        rng.shuffle(group)
        if len(group) < quota:
            raise SystemExit(f"pool has only {len(group)} {family} tasks, need {quota} for valid")
        extras.extend(group[:quota])
        remaining.extend(group[quota:])
    remaining.sort(key=lambda r: r["origin_index"])
    return extras, remaining


def partition_train(task_ids: list[str], seed: int) -> tuple[list[str], list[str]]:
    shuffled = list(task_ids)
    random.Random(seed).shuffle(shuffled)
    n_sft = len(shuffled) // 2
    return sorted(shuffled[:n_sft]), sorted(shuffled[n_sft:])


def write_split(
    out_dir: Path,
    name: str,
    task_ids: list[str],
    by_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    index_path = out_dir / f"{name}.json"
    record_path = out_dir / f"{name}.jsonl"
    index_path.write_text(
        json.dumps(
            {
                "split": name,
                "description": DESCRIPTIONS[name],
                "partition_seed": PARTITION_SEED,
                "count": len(task_ids),
                "task_ids": task_ids,
            },
            indent=2,
        )
    )
    families: Counter[str] = Counter()
    with record_path.open("w") as handle:
        for task_id in task_ids:
            record = dict(by_id[task_id])
            record["split"] = name
            families[record["operation_family"]] += 1
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return {
        "count": len(task_ids),
        "index_file": index_path.name,
        "record_file": record_path.name,
        "index_sha256": sha256_of(index_path),
        "records_sha256": sha256_of(record_path),
        "operation_families": dict(sorted(families.items())),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", default="data/dbbench/raw")
    parser.add_argument("--out-dir", default="data/dbbench")
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    processed_dir = out_dir / "processed"
    splits_dir = out_dir / "splits"
    processed_dir.mkdir(parents=True, exist_ok=True)
    splits_dir.mkdir(parents=True, exist_ok=True)

    for required in ("standard.jsonl", "dev.jsonl", "db_out_new.jsonl"):
        if not (raw_dir / required).exists():
            raise SystemExit(f"missing {raw_dir / required}; run scripts/download_dbbench_raw.py first")

    print("[1/4] loading official files ...", flush=True)
    official_test = [attach(row, origin="test", origin_index=i) for i, row in enumerate(load_jsonl(raw_dir / "standard.jsonl"))]
    official_dev = [attach(row, origin="dev", origin_index=i) for i, row in enumerate(load_jsonl(raw_dir / "dev.jsonl"))]
    pool_raw = load_jsonl(raw_dir / "db_out_new.jsonl")
    pool, dropped = dedupe_pool(pool_raw)
    print(f"      test {len(official_test)}  dev {len(official_dev)}  pool {len(pool)} (dropped {dropped} duplicate identities)")

    test_ids = {identity_of(r) for r in official_test}
    dev_ids = {identity_of(r) for r in official_dev}
    pool_ids = {identity_of(r) for r in pool}
    if test_ids & pool_ids or dev_ids & pool_ids or test_ids & dev_ids:
        raise SystemExit("official Test/Dev overlap the training pool; refusing to mix identities")

    print("[2/4] carving 140 stratified extras for valid ...", flush=True)
    extras, remaining = carve_val_extras(pool, PARTITION_SEED)
    if len(extras) != 140:
        raise SystemExit(f"expected 140 extras, got {len(extras)}")

    valid_records = official_dev + extras
    train_records = remaining
    if len(valid_records) != 200:
        raise SystemExit(f"expected valid=200, got {len(valid_records)}")

    print("[3/4] assigning goal_index and partitioning train ...", flush=True)
    # Frozen identity order: official test, valid (Dev then extras), remaining pool
    # in origin_index order. goal_index is this script's coordinate, like ALFWorld.
    all_records: list[dict[str, Any]] = []
    all_records.extend(official_test)
    all_records.extend(valid_records)
    train_records = sorted(train_records, key=lambda r: r["origin_index"])
    all_records.extend(train_records)
    for index, record in enumerate(all_records):
        record["goal_index"] = index

    by_id = {record["task_id"]: record for record in all_records}
    if len(by_id) != len(all_records):
        raise SystemExit("task_id collision after attaching origins")

    tasks_path = processed_dir / "tasks.jsonl"
    with tasks_path.open("w") as handle:
        for record in all_records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    train_ids = [r["task_id"] for r in train_records]
    sft_ids, rl_ids = partition_train(train_ids, PARTITION_SEED)
    assert set(sft_ids) | set(rl_ids) == set(train_ids)
    assert not set(sft_ids) & set(rl_ids)

    print("[4/4] writing splits ...", flush=True)
    specs = [
        ("test", [r["task_id"] for r in official_test]),
        ("valid", [r["task_id"] for r in valid_records]),
        ("train", train_ids),
        ("train_sft", sft_ids),
        ("train_rl", rl_ids),
    ]

    download_path = raw_dir / "download.json"
    manifest = {
        "dataset": "DBBench (AgentBench official Test/Dev + db_out_new training pool)",
        "raw_files": json.loads(download_path.read_text()) if download_path.exists() else {},
        "partition_seed": PARTITION_SEED,
        "num_tasks": len(all_records),
        "pool_rows": len(pool_raw),
        "pool_unique": len(pool),
        "pool_duplicates_dropped": dropped,
        "val_composition": {
            "official_dev": 60,
            "pool_extras": 140,
            "extra_quota": dict(VAL_EXTRA_QUOTA),
            "note": "extras stratified by operation family so valid is 67/67/66 SELECT/INSERT/UPDATE",
        },
        "goal_index_ranges": {
            "test": [0, len(official_test)],
            "valid": [len(official_test), len(official_test) + len(valid_records)],
            "train": [len(official_test) + len(valid_records), len(all_records)],
        },
        "tasks_file": {
            "path": str(tasks_path.relative_to(out_dir)),
            "sha256": sha256_of(tasks_path),
        },
        "gold_fields": ["label", "sql", "answer_md5", "evaluation"],
        "split_roles": {
            "test": "official standard.jsonl",
            "valid": "official dev.jsonl + 140 stratified pool extras",
            "train": "unique db_out_new minus valid extras",
        },
        "splits": {},
    }
    for name, task_ids in specs:
        manifest["splits"][name] = write_split(splits_dir, name, task_ids, by_id)

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    print()
    for name, task_ids in specs:
        info = manifest["splits"][name]
        families = "  ".join(f"{k}:{v}" for k, v in info["operation_families"].items())
        print(f"  {name:10s} {len(task_ids):5d}  {families}")
    print(f"\nmanifest -> {out_dir / 'manifest.json'}")


if __name__ == "__main__":
    main()

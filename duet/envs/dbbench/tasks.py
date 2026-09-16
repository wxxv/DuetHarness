"""Reading the frozen DBBench partitions.

Same two-loader split as WebShop and ALFWorld. `load_split` returns only the
policy-visible half of each record; `load_gold_records` keeps the gold SQL,
label and table-hash fields and must never be reachable from harness-context
construction.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from duet.config import DBBENCH_PROCESSED_DIR, DBBENCH_SPLITS_DIR

SPLIT_NAMES = ("test", "valid", "train", "train_sft", "train_rl")

GOLD_FIELDS = frozenset({"label", "sql", "answer_md5", "evaluation"})


@dataclass(frozen=True)
class TaskRef:
    """A task identity plus the question the policy is shown."""

    goal_index: int
    instruction_text: str
    split: str
    task_id: str
    operation_family: str


def _split_path(split: str):
    if split not in SPLIT_NAMES:
        raise ValueError(f"unknown split {split!r}, expected one of {SPLIT_NAMES}")
    path = DBBENCH_SPLITS_DIR / f"{split}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"missing {path}; run scripts/prepare_dbbench_data.py first")
    return path


@lru_cache(maxsize=None)
def load_split(split: str) -> tuple[TaskRef, ...]:
    """Task identities and questions for a partition, in frozen file order."""
    tasks = []
    with _split_path(split).open() as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            tasks.append(
                TaskRef(
                    goal_index=int(record["goal_index"]),
                    instruction_text=record["instruction_text"],
                    split=split,
                    task_id=record["task_id"],
                    operation_family=record["operation_family"],
                )
            )
    return tuple(tasks)


def load_gold_records(split: str) -> list[dict[str, Any]]:
    """Full task records, gold SQL and labels included. Analysis paths only."""
    with _split_path(split).open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


@lru_cache(maxsize=None)
def all_tasks() -> dict[int, dict[str, Any]]:
    """Every frozen task, keyed by `goal_index`, from the master list.

    What the env service resolves a session through. Deliberately not a split:
    `goal_index` is unique across the 5,132 identities, so the same endpoint
    serves training and evaluation. The file carries gold SQL and labels; they
    stay in this process and never cross the wire.
    """
    path = DBBENCH_PROCESSED_DIR / "tasks.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"missing {path}; run scripts/prepare_dbbench_data.py first")
    records: dict[int, dict[str, Any]] = {}
    with path.open() as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            records[int(record["goal_index"])] = record
    return records

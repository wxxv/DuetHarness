"""Reading the frozen WebShop partitions.

Two loaders, deliberately named apart. `load_split` returns only the
policy-visible half of each record and is what the rollout path uses.
`load_gold_records` returns everything including the target asin and its
attributes; it exists for failure analysis and must never be reachable from
harness-context construction.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from duet.config import WEBSHOP_SPLITS_DIR

SPLIT_NAMES = ("test", "dev", "train", "train_sft", "train_rl")

#: Fields of a goal record that reveal the verifier's target.
GOLD_FIELDS = frozenset({"asin", "attributes", "goal_options", "price_upper", "category", "query", "name", "product_category", "weight"})


@dataclass(frozen=True)
class TaskRef:
    """A task identity plus the instruction the policy is shown."""

    goal_index: int
    instruction_text: str
    split: str


def _split_path(split: str) -> Path:
    if split not in SPLIT_NAMES:
        raise ValueError(f"unknown split {split!r}, expected one of {SPLIT_NAMES}")
    path = WEBSHOP_SPLITS_DIR / f"{split}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"missing {path}; run scripts/prepare_webshop_data.py first")
    return path


@lru_cache(maxsize=None)
def load_split(split: str) -> tuple[TaskRef, ...]:
    """Task identities and instructions for a partition, in frozen file order."""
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
                )
            )
    return tuple(tasks)


def load_gold_records(split: str) -> list[dict[str, Any]]:
    """Full goal records, target asin included. Analysis and reward paths only."""
    with _split_path(split).open() as handle:
        return [json.loads(line) for line in handle if line.strip()]

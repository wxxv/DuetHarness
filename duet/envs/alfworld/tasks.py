"""Reading the frozen ALFWorld partitions.

Same two-loader split as the WebShop side, and for the same reason. `load_split`
returns only the policy-visible half of each record and is what the rollout path
uses; `load_gold_records` returns everything including the expert walkthrough and
the verifier's pddl params, and must never be reachable from harness-context
construction.

`TaskRef.goal_index` carries the `game_index` from `processed/games.jsonl`. The
name is WebShop's, kept deliberately: `duet/phase_e/batches.py`,
`duet/rollout/driver.py`, `duet/rollout/trajectory.py` and Phase-P all key tasks
on an integer, and a second field name for the same role would fork every one of
them. `game_index` is unique across all 4,027 games, so it serves as that key
directly. `game_id` travels alongside for anything that needs to name the task in
a report, since it is the identity that survives a re-download -- ALFWorld
collects games with `os.walk`, whose order no other machine reproduces.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from duet.config import ALFWORLD_DATA_ROOT, ALFWORLD_PROCESSED_DIR, ALFWORLD_SPLITS_DIR

SPLIT_NAMES = ("train", "train_sft", "train_rl", "valid", "test_unseen", "test_seen")

#: Fields of a game record that reveal the expert plan or the verifier's target.
#: `expert_steps` is derived from the walkthrough, so it leaks its length.
GOLD_FIELDS = frozenset({"walkthrough", "pddl_params", "expert_steps"})


@dataclass(frozen=True)
class TaskRef:
    """A task identity plus the goal text the policy is shown."""

    goal_index: int
    instruction_text: str
    split: str
    game_id: str
    game_file: str

    @property
    def game_path(self) -> Path:
        """Absolute path to the game.tw-pddl, for the env service to register."""
        return ALFWORLD_DATA_ROOT / self.game_file


def _split_path(split: str) -> Path:
    if split not in SPLIT_NAMES:
        raise ValueError(f"unknown split {split!r}, expected one of {SPLIT_NAMES}")
    path = ALFWORLD_SPLITS_DIR / f"{split}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"missing {path}; run scripts/prepare_alfworld_data.py first")
    return path


@lru_cache(maxsize=None)
def load_split(split: str) -> tuple[TaskRef, ...]:
    """Task identities and goal text for a partition, in frozen file order.

    `instruction_text` is the verbatim `task_text`, prefix included, because that
    is the string the environment prints into the opening observation -- verified
    against a live env for all six task types by
    `scripts/probe_alfworld_env.py`. The de-prefixed `goal` in the record exists
    for reports and prompts that would rather not repeat "Your task is to:".
    """
    tasks = []
    with _split_path(split).open() as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            tasks.append(
                TaskRef(
                    goal_index=int(record["game_index"]),
                    instruction_text=record["task_text"],
                    split=split,
                    game_id=record["game_id"],
                    game_file=record["game_file"],
                )
            )
    return tuple(tasks)


@lru_cache(maxsize=None)
def game_files_by_index(split: str) -> dict[int, str]:
    """`game_index` -> game file path, relative to the ALFWorld data root.

    The env service resolves a session's task through this rather than through a
    position in the split, so a session cannot silently open a different game
    because a caller counted from a different offset.
    """
    return {task.goal_index: task.game_file for task in load_split(split)}


@lru_cache(maxsize=None)
def all_games() -> dict[int, dict[str, Any]]:
    """Every frozen game, keyed by `game_index`, from the master list.

    What the env service resolves a `goal_index` through. Deliberately not a
    split: `game_index` is unique across all 4,027 games, so the service needs no
    opinion about which partition a request came from, and the same session
    endpoint serves training and evaluation alike.

    This reads `processed/games.jsonl`, which carries the gold walkthrough. The
    service is the one place that legitimately holds it -- it never crosses the
    wire -- so callers on the loop side must keep using `load_split`.
    """
    path = ALFWORLD_PROCESSED_DIR / "games.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"missing {path}; run scripts/prepare_alfworld_data.py first")
    with path.open() as handle:
        records = [json.loads(line) for line in handle if line.strip()]
    return {int(record["game_index"]): record for record in records}


def load_gold_records(split: str) -> list[dict[str, Any]]:
    """Full game records, expert walkthrough included. Analysis paths only."""
    with _split_path(split).open() as handle:
        return [json.loads(line) for line in handle if line.strip()]

"""Pairing an evidence batch $B_i$ with a transfer batch $B_i^+$.

Algorithm 1 step 2 asks for two things of the pair. The tasks must be disjoint,
so a patch cannot score on $B_i^+$ by having memorised $B_i$. And $B_i^+$ must
never be shown to the editor, so the transfer gain measures generalisation rather
than a second look at the same evidence.

Both are enforced structurally here rather than by convention: the shuffled task
pool is cut into two halves, evidence blocks and transfer blocks, and a task that
appears in one half never appears in the other. Nothing downstream has to
remember the rule.

`identity` is the other half of the contract. A paired reward compares $J_B$
before and after a patch, so the two runs must cover exactly the same tasks in the
same order; a silently reordered or short batch would show up as a patch effect.
Every rerun is checked against the batch's identity hash.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from typing import Any, Sequence

from duet.envs.registry import Task


class BatchIdentityError(RuntimeError):
    """A rerun did not cover the tasks the batch was built from."""


def batch_identity(tasks: Sequence[Task]) -> str:
    """A hash of the task identities, in order."""
    payload = ",".join(str(task.goal_index) for task in tasks)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def check_identity(tasks: Sequence[Task], goal_indices: Sequence[int], *, where: str) -> None:
    """Raise unless a rerun covered exactly this batch, in order."""
    expected = tuple(task.goal_index for task in tasks)
    actual = tuple(goal_indices)
    if expected != actual:
        raise BatchIdentityError(
            f"{where}: expected goal indices {expected[:6]}... ({len(expected)} tasks), "
            f"got {actual[:6]}... ({len(actual)} tasks)"
        )


@dataclass(frozen=True)
class PairedBatch:
    """One evidence batch and the disjoint transfer batch it is scored against."""

    index: int
    evidence: tuple[Task, ...]
    transfer: tuple[Task, ...]

    def __post_init__(self) -> None:
        shared = {task.goal_index for task in self.evidence} & {
            task.goal_index for task in self.transfer
        }
        if shared:
            raise ValueError(f"evidence and transfer batches share tasks {sorted(shared)}")

    @property
    def identity(self) -> str:
        return f"{batch_identity(self.evidence)}/{batch_identity(self.transfer)}"

    @property
    def size(self) -> int:
        return len(self.evidence)

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "identity": self.identity,
            "evidence_goal_indices": [task.goal_index for task in self.evidence],
            "transfer_goal_indices": [task.goal_index for task in self.transfer],
        }


def pool_capacity(pool_size: int, batch_size: int) -> int:
    """How many paired batches a pool of this size can yield."""
    return pool_size // (2 * batch_size)


def make_paired_batches(
    tasks: Sequence[Task],
    *,
    batch_size: int,
    count: int,
    seed: int = 0,
    offset: int = 0,
) -> list[PairedBatch]:
    """Cut `count` disjoint evidence/transfer pairs from a task pool.

    Needs `2 * count * batch_size` tasks. The pool is shuffled once with the given
    seed, so a run is reproducible from `(split, seed, batch_size, offset, count)`
    alone and two methods being compared can be handed the same task identities.

    `offset` skips batches, which is how several legs of one collection divide a
    split between them instead of each resampling it. That only works because the
    halves are cut at the pool's capacity rather than at `count`: were the
    boundary to move with how many batches a leg asked for, a later leg's
    evidence would be an earlier leg's transfer, and the transfer half would stop
    being the unseen one.
    """
    if batch_size <= 0 or count <= 0:
        raise ValueError("batch_size and count must be positive")
    if offset < 0:
        raise ValueError("offset must not be negative")
    needed = 2 * count * batch_size
    if len(tasks) < needed:
        raise ValueError(
            f"{count} paired batches of {batch_size} need {needed} tasks, pool holds {len(tasks)}"
        )
    capacity = pool_capacity(len(tasks), batch_size)
    if offset + count > capacity:
        raise ValueError(
            f"offset {offset} plus {count} batches runs past the pool's {capacity} "
            f"batches of {batch_size}"
        )

    pool = list(tasks)
    random.Random(seed).shuffle(pool)
    evidence_pool = pool[: capacity * batch_size]
    transfer_pool = pool[capacity * batch_size : 2 * capacity * batch_size]

    return [
        PairedBatch(
            index=index,
            evidence=tuple(evidence_pool[index * batch_size : (index + 1) * batch_size]),
            transfer=tuple(transfer_pool[index * batch_size : (index + 1) * batch_size]),
        )
        for index in range(offset, offset + count)
    ]


__all__ = [
    "BatchIdentityError",
    "PairedBatch",
    "batch_identity",
    "check_identity",
    "make_paired_batches",
    "pool_capacity",
]

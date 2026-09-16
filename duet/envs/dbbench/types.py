"""Wire format between the DBBench env service and the training loop.

Stdlib only. The split of fields *is* the information boundary: `Observation`
carries the schema the policy is shown and the result of SQL it itself ran.
Gold SQL, labels and table hashes never appear here. `verbose_info` is the
verifier's breakdown and is populated only once the episode is over.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

PHASE_SCHEMA = "schema"
PHASE_RESULT = "result"
PHASE_COMMITTED = "committed"


@dataclass(frozen=True)
class Observation:
    """Everything the policy can observe at one point in an episode."""

    text: str
    phase: str
    tables: list[str]
    had_error: bool
    row_count: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> Observation:
        return cls(
            text=payload["text"],
            phase=payload["phase"],
            tables=list(payload["tables"]),
            had_error=bool(payload["had_error"]),
            row_count=payload.get("row_count"),
        )


@dataclass(frozen=True)
class SessionHandle:
    """A leased env slot, plus the opening observation of the episode."""

    session_id: str
    goal_index: int
    instruction_text: str
    observation: Observation

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> SessionHandle:
        return cls(
            session_id=payload["session_id"],
            goal_index=int(payload["goal_index"]),
            instruction_text=payload["instruction_text"],
            observation=Observation.from_dict(payload["observation"]),
        )


@dataclass(frozen=True)
class StepOutcome:
    """Result of one env.step.

    `reward` is non-zero only on the terminal commit. `action_recognised` is
    true when a well-formed action reached the database, including a SQL
    statement the engine rejected -- the attempt itself is what the harness
    has to see.
    """

    observation: Observation
    reward: float
    done: bool
    action_recognised: bool
    verbose_info: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> StepOutcome:
        return cls(
            observation=Observation.from_dict(payload["observation"]),
            reward=float(payload["reward"]),
            done=bool(payload["done"]),
            action_recognised=bool(payload["action_recognised"]),
            verbose_info=dict(payload.get("verbose_info") or {}),
        )


__all__ = [
    "PHASE_COMMITTED",
    "PHASE_RESULT",
    "PHASE_SCHEMA",
    "Observation",
    "SessionHandle",
    "StepOutcome",
]

"""Wire format between the ALFWorld env service and the training loop.

Stdlib only, and shared verbatim by both conda envs -- `alfworld` runs the
TextWorld games, `duet` runs the loop -- so the two halves cannot drift apart.
Plain dataclasses rather than pydantic models, for the same reason the WebShop
wire format is: the two environments carry different pydantic majors.

The split of fields here *is* the information boundary. `Observation` carries
only what the policy can see: the room text, and the commands the game will
accept right now. The expert walkthrough and the pddl params, which the frozen
split records keep for verification, never cross this wire during an episode.

Two details of TextWorld's semantics are load-bearing and easy to get wrong:

* `done` is raised both when the task is won *and* when `max_episode_steps` runs
  out. The service therefore registers games with a ceiling far above any harness
  budget, so the episode's own `max_steps` always fires first and a `done` on
  this wire means the game ended on its own terms.
* the reward is `info['won']`, not TextWorld's score. ALFWorld gives binary
  success, so `reward` here is 0.0 or 1.0 and there is no partial credit to
  report -- unlike WebShop, where the verifier's components are worth carrying.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

#: Commands TextWorld accepts everywhere and that do not advance the task. They
#: are always in `admissible`, so a policy can burn its whole budget on them.
META_COMMANDS = frozenset({"help", "look", "inventory"})


@dataclass(frozen=True)
class Observation:
    """Everything the policy can observe at one point in an episode."""

    text: str
    #: `info['admissible_commands']`: exactly the commands the game will act on.
    admissible: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> Observation:
        return cls(
            text=payload["text"],
            admissible=list(payload["admissible"]),
        )


@dataclass(frozen=True)
class SessionHandle:
    """A leased env slot, plus the opening observation of the episode."""

    session_id: str
    #: `TaskRef.goal_index`, i.e. the `game_index` of the frozen split record.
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

    `action_recognised` is decided by the service against the admissible list it
    held *before* the step, not by matching the observation text. ALFWorld's
    refusal is the bare string "Nothing happens.", which a legitimate observation
    could also produce.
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


__all__ = ["META_COMMANDS", "Observation", "SessionHandle", "StepOutcome"]

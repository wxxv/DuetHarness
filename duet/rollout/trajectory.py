"""Trajectory records.

The shape here is chosen for the Phase-E evidence packet, not just for
debugging: per-turn action recognition, repeats, blocked actions and hook
attribution are exactly the signals the editor needs to see, and they have to be
recorded while the episode runs because they cannot be reconstructed afterwards
from the message list alone.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

#: Why an episode stopped. The first two are the benchmark's own terminal states,
#: the rest are the harness or the runtime cutting the episode short.
#:
#: `purchased` is WebShop's and keeps its name: it is written into every report
#: under `runs/`, so renaming it would strand those. ALFWorld has no purchase, so
#: it reports `completed` instead, and code that means "the environment declared
#: this episode over" tests `TERMINAL_END_REASONS` rather than either name.
END_PURCHASED = "purchased"
END_COMPLETED = "completed"
END_STEP_BUDGET = "step_budget_exhausted"
END_CONTEXT_BUDGET = "context_budget_exhausted"
END_UNRECOGNISED = "unrecognised_action_limit"
END_SAMPLER_STOPPED = "sampler_stopped"
END_ERROR = "error"

#: Reasons that mean the environment ended the episode, rather than a budget did.
TERMINAL_END_REASONS = frozenset({END_PURCHASED, END_COMPLETED})


@dataclass
class Turn:
    """One policy decision and everything the harness did around it."""

    index: int
    #: What the policy emitted, verbatim.
    raw_response: str
    #: The action string after `normalize_action` effects, or None if blocked.
    action: str | None
    action_type: str | None
    action_recognised: bool
    #: Effects fired around this turn, keyed by hook name.
    effects: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    blocked: bool = False
    block_message: str | None = None
    observation: str = ""
    page_type: str = ""
    reward: float = 0.0
    done: bool = False
    prompt_tokens: int = 0
    completion_tokens: int = 0
    env_seconds: float = 0.0
    sample_seconds: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> Turn:
        known = {field_name for field_name in cls.__dataclass_fields__}
        return cls(**{key: value for key, value in payload.items() if key in known})


@dataclass
class Trajectory:
    """A complete episode under one (policy, harness) pair."""

    goal_index: int
    instruction_text: str
    harness_name: str
    harness_fingerprint: str
    turns: list[Turn] = field(default_factory=list)
    reward: float = 0.0
    success: bool = False
    end_reason: str = END_ERROR
    env_steps: int = 0
    #: Verifier breakdown; gold-derived, so it lives here and never in a hook ctx.
    verifier_info: dict[str, Any] = field(default_factory=dict)
    hook_stats: dict[str, Any] = field(default_factory=dict)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    wall_seconds: float = 0.0
    error: str | None = None
    #: Which benchmark produced this episode, so its signals can be read back
    #: without the reader having to know. Defaults to WebShop because every
    #: trajectory recorded before ALFWorld existed came from there, and those
    #: reports are still loaded by `run_test` and the Phase-E rebuild path.
    benchmark: str = "webshop"

    @property
    def num_turns(self) -> int:
        return len(self.turns)

    def runtime_signals(self) -> dict[str, Any]:
        """Aggregate counters the evidence packet reports per trajectory.

        Everything here is derivable from what the policy itself saw, which is
        what keeps the packet inside the information boundary.

        The generic counts -- turns, refusals, blocks, exact repeats -- mean the
        same thing everywhere and are computed here. What *kind* of action was
        taken, and what counts as having made progress, only mean something inside
        a benchmark, so the adapter supplies those. WebShop's slice reproduces
        exactly the keys and values every report under `runs/` was written with.
        """
        actions = [turn.action for turn in self.turns if turn.action]
        unrecognised = sum(1 for turn in self.turns if turn.action and not turn.action_recognised)
        return {
            "turns": self.num_turns,
            "env_steps": self.env_steps,
            **self.adapter().trajectory_signals(self.turns),
            "unrecognised_actions": unrecognised,
            "blocked_actions": sum(1 for turn in self.turns if turn.blocked),
            "repeated_actions": len(actions) - len(set(actions)),
            "end_reason": self.end_reason,
        }

    def adapter(self) -> Any:
        """The benchmark adapter that produced this episode.

        How a reader of a finished trajectory learns which signals it carries and
        how to read them, without being told the benchmark separately.
        """
        # Imported here rather than at module scope: the adapters import this
        # module for their `end_reason` constants, so a top-level import would
        # close the cycle.
        from duet.envs.registry import get_benchmark

        return get_benchmark(self.benchmark).adapter

    def to_dict(self) -> dict[str, Any]:
        return {
            "goal_index": self.goal_index,
            "benchmark": self.benchmark,
            "instruction_text": self.instruction_text,
            "harness_name": self.harness_name,
            "harness_fingerprint": self.harness_fingerprint,
            "reward": self.reward,
            "success": self.success,
            "end_reason": self.end_reason,
            "env_steps": self.env_steps,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "wall_seconds": round(self.wall_seconds, 2),
            "error": self.error,
            "verifier_info": self.verifier_info,
            "hook_stats": self.hook_stats,
            "runtime_signals": self.runtime_signals(),
            "turns": [turn.to_dict() for turn in self.turns],
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> Trajectory:
        """Reload a written trajectory. `runtime_signals` is derived, so it is
        recomputed rather than read back."""
        known = {field_name for field_name in cls.__dataclass_fields__} - {"turns"}
        return cls(
            turns=[Turn.from_dict(item) for item in payload.get("turns") or []],
            **{key: value for key, value in payload.items() if key in known},
        )

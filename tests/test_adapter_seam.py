"""Proof that the episode state machine carries no WebShop assumptions.

The golden WebShop snapshot pins that the refactor changed nothing. It cannot
show the other half: that the adapter seam is real rather than cosmetic. So this
drives the same `Episode` with a deliberately un-WebShop-like benchmark -- free
text commands instead of a two-verb grammar, an environment-supplied admissible
list instead of page buttons, and no committing action at all -- and checks the
state machine still runs it end to end.

The toy benchmark is shaped like ALFWorld on purpose, so anything the seam is
still missing shows up here rather than half way through building the real
adapter.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import pytest

from duet.harness.hooks import (
    HOOK_ON_AFTER_FEEDBACK,
    HOOK_ON_BEFORE_ACTION,
    HOOK_ON_BEFORE_COMMIT,
    HOOK_ON_BEFORE_DECISION,
    HOOK_ON_EPISODE_START,
    default_params,
)
from duet.harness.patch import Patch, apply_patch
from duet.harness.spec import HarnessSpec
from duet.rollout.adapter import fit_text
from duet.rollout.driver import run_episode
from duet.rollout.episode import Episode
from duet.rollout.sampler import ScriptedSampler
from duet.rollout.trajectory import END_COMPLETED

TOY_PROTOCOL = "Type one command per turn. The commands you may use are listed each turn."

#: Four points, not five: this benchmark has no single committing action, so
#: `on_before_commit` is a position it does not have rather than one it ignores.
TOY_HOOKS = (
    HOOK_ON_EPISODE_START,
    HOOK_ON_BEFORE_DECISION,
    HOOK_ON_BEFORE_ACTION,
    HOOK_ON_AFTER_FEEDBACK,
)


@dataclass(frozen=True)
class ToyObservation:
    text: str
    location: str
    admissible: tuple[str, ...]
    finished: bool = False


@dataclass(frozen=True)
class ToyOutcome:
    observation: ToyObservation
    reward: float
    done: bool
    action_recognised: bool
    verbose_info: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ToyHandle:
    session_id: str
    observation: ToyObservation


class ToyAdapter:
    """A free-text command language with no commit action."""

    name = "toy"
    action_protocol = TOY_PROTOCOL
    hook_names = TOY_HOOKS
    unparseable_message = "Reply with exactly one command and nothing else."
    terminal_end_reason = END_COMPLETED
    binary_reward = True

    def instruction_line(self, instruction_text: str) -> str:
        return f"Your task: {instruction_text}"

    def observation_of(self, payload: Any) -> ToyObservation:
        return payload.observation

    def parse_action(self, raw_response: str) -> str | None:
        line = (raw_response or "").strip().splitlines()
        text = line[-1].strip().lower() if line else ""
        return text or None

    def action_type(self, action: str | None) -> str | None:
        return action.split()[0] if action else None

    def is_commit(self, action: str) -> bool:
        return False

    def is_admissible(self, action: str, observation: ToyObservation | None) -> bool:
        return observation is not None and action in observation.admissible

    def action_context(self, action: str, observation: ToyObservation | None) -> dict[str, Any]:
        return {
            "raw": action,
            "type": self.action_type(action),
            "is_commit": False,
            "in_admissible": self.is_admissible(action, observation),
        }

    def observation_text(
        self, observation: ToyObservation | None, *, max_chars: int | None = None
    ) -> str:
        return fit_text(observation.text if observation is not None else "", max_chars)

    def observation_kind(self, observation: ToyObservation | None) -> str:
        return observation.location if observation is not None else ""

    def observation_context(self, observation: ToyObservation) -> dict[str, Any]:
        return {
            "text": observation.text,
            "location": observation.location,
            "admissible": list(observation.admissible),
        }

    def history_context(self, kinds: Sequence[str]) -> Mapping[str, Any]:
        return {"locations": list(kinds)}

    def is_terminal(self, observation: ToyObservation | None) -> bool:
        return observation is not None and observation.finished

    def is_success(self, reward: float) -> bool:
        return reward >= 1.0


class ToyEnv:
    """Two rooms and a goal object; solved by go -> take -> put."""

    adapter = ToyAdapter()

    def __init__(self) -> None:
        self.actions: list[str] = []
        self.closed: list[str] = []
        self._holding = False
        self._at_shelf = False

    async def open_session(self, goal_index: int) -> ToyHandle:
        return ToyHandle(session_id="toy-1", observation=self._observe())

    async def step(self, session_id: str, action: str) -> ToyOutcome:
        self.actions.append(action)
        recognised = action in self._observe().admissible
        if recognised:
            if action == "go to shelf":
                self._at_shelf = True
            elif action == "take mug":
                self._holding = True
            elif action == "put mug on shelf":
                observation = ToyObservation(
                    text="You put the mug on the shelf.",
                    location="shelf",
                    admissible=(),
                    finished=True,
                )
                return ToyOutcome(observation, reward=1.0, done=True, action_recognised=True)
        return ToyOutcome(self._observe(), reward=0.0, done=False, action_recognised=recognised)

    async def close_session(self, session_id: str) -> None:
        self.closed.append(session_id)

    def _observe(self) -> ToyObservation:
        if not self._at_shelf:
            return ToyObservation(
                text="You are in the kitchen. You see a mug.",
                location="kitchen",
                admissible=("go to shelf", "take mug"),
            )
        admissible = ("put mug on shelf",) if self._holding else ("take mug",)
        return ToyObservation(
            text="You are at the shelf.", location="shelf", admissible=admissible
        )


@dataclass(frozen=True)
class ToyTask:
    goal_index: int = 0
    instruction_text: str = "put a mug on the shelf"
    split: str = "test"


SOLUTION = ["take mug", "go to shelf", "put mug on shelf"]


def toy_spec() -> HarnessSpec:
    return HarnessSpec(name="none", params=default_params(), benchmark=ToyAdapter.name)


async def test_the_state_machine_runs_a_non_webshop_benchmark():
    trajectory = await run_episode(
        ToyTask(), toy_spec(), ToyEnv(), ScriptedSampler(SOLUTION)
    )
    assert trajectory.end_reason == END_COMPLETED
    assert trajectory.success
    assert trajectory.env_steps == 3
    # `page_type` is the record's historical field name; it holds whatever the
    # adapter calls an observation label.
    assert [turn.page_type for turn in trajectory.turns] == ["kitchen", "shelf", "shelf"]


async def test_the_toy_protocol_and_label_reach_the_prompt():
    episode = Episode(ToyTask(), toy_spec(), ToyEnv())
    decision = await episode.start()
    system, first_user = decision.messages[0], decision.messages[-1]
    assert system["content"] == TOY_PROTOCOL
    assert first_user["content"].startswith("Your task: put a mug on the shelf")
    assert "Customer instruction" not in first_user["content"]


async def test_a_hook_sees_the_toy_context_schema():
    spy = '''
def hook(ctx, nb):
    nb.setdefault("seen", []).append(ctx)
    return None
'''.strip()
    spec, _ = apply_patch(
        Patch.from_dict(
            {
                "actions": [
                    {"type": "add_hook", "hook": hook, "hook_id": f"spy.{hook}", "code": spy}
                    for hook in TOY_HOOKS
                ]
            }
        ),
        toy_spec(),
    )
    episode = Episode(ToyTask(), spec, ToyEnv())
    await episode.start()
    for action in SOLUTION:
        await episode.submit(action)
    contexts = episode.runtime.notebook["seen"]

    assert {ctx["hook"] for ctx in contexts} == set(TOY_HOOKS)
    observed = next(ctx for ctx in contexts if ctx["observation"] is not None)
    assert set(observed["observation"]) == {"text", "location", "admissible"}
    assert "locations" in observed["history"] and "page_types" not in observed["history"]
    acted = next(ctx for ctx in contexts if ctx["action"] is not None)
    assert set(acted["action"]) == {"raw", "type", "is_commit", "in_admissible"}


async def test_a_commit_hook_never_fires_where_there_is_no_commit():
    """The position the toy adapter omits stays silent even when patched.

    A patch may still install here -- validation is benchmark-blind on purpose --
    but such a hook is inert, which is how the reward already treats it.
    """
    marker = 'def hook(ctx, nb):\n    nb["commit_fired"] = True\n    return None'
    spec, _ = apply_patch(
        Patch.from_dict(
            {
                "actions": [
                    {
                        "type": "add_hook",
                        "hook": HOOK_ON_BEFORE_COMMIT,
                        "hook_id": "spy.commit",
                        "code": marker,
                    }
                ]
            }
        ),
        toy_spec(),
    )
    episode = Episode(ToyTask(), spec, ToyEnv())
    state = await episode.start()
    for action in SOLUTION:
        state = await episode.submit(action)
    assert state.trajectory.success
    assert "commit_fired" not in episode.runtime.notebook
    assert episode.runtime.stats.fired == {}


async def test_a_patch_keeps_the_benchmark_its_bounds_came_from():
    """`apply_patch` builds a fresh spec, so this is easy to lose silently."""
    patched, _ = apply_patch(
        Patch.from_dict({"actions": [{"type": "set_param", "key": "max_steps", "value": 9}]}),
        toy_spec(),
    )
    assert patched.benchmark == ToyAdapter.name
    assert patched.param("max_steps") == 9


def test_a_harness_from_another_benchmark_is_refused_rather_than_clamped():
    """Pointing `--harness` at another run's best harness is the likely mistake."""
    webshop_spec = HarnessSpec(name="h_best", params=default_params())
    with pytest.raises(ValueError, match="benchmark 'webshop' but the environment is 'toy'"):
        Episode(ToyTask(), webshop_spec, ToyEnv())

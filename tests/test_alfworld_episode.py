"""The ALFWorld adapter driven through the real state machine.

The env service does not exist yet, so this stands in a fake game behind the
*real* adapter and the real `Observation`/`StepOutcome` wire types. What it is
here to prove is the thing that is easy to get wrong and invisible when wrong:
that ALFWorld's 50-step budget actually reaches the episode instead of being
clamped back to WebShop's 30, and that the admissible list the protocol tells the
policy to choose from survives into the prompt.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pytest

from duet.envs.alfworld.adapter import ALFWorldAdapter
from duet.envs.alfworld.types import Observation, StepOutcome
from duet.harness.hooks import default_params
from duet.harness.spec import HarnessSpec
from duet.rollout.driver import run_episode
from duet.rollout.episode import Episode
from duet.rollout.sampler import ScriptedSampler
from duet.rollout.trajectory import END_COMPLETED, END_STEP_BUDGET

GOAL = "Your task is to: put some alarmclock on desk."


#: The frozen expert walkthrough of `pick_and_place_simple-AlarmClock-None-Desk-310`.
EXPERT_PLAN = [
    "go to sidetable 1",
    "take alarmclock 1 from sidetable 1",
    "go to desk 1",
    "move alarmclock 1 to desk 1",
]


@dataclass
class FakeGame:
    """The expert plan above, with the admissible sets a real game would offer.

    Faithful about the one rule that shapes the phase labels: the robot carries at
    most one object, so `take` and `move` are never offered together.
    """

    adapter = ALFWorldAdapter()

    actions: list[str] = field(default_factory=list)
    closed: list[str] = field(default_factory=list)
    at: str = ""
    holding: bool = False

    async def open_session(self, goal_index: int):
        return _Handle(session_id="aw-1", observation=self._observe())

    async def step(self, session_id: str, action: str) -> StepOutcome:
        self.actions.append(action)
        recognised = action in self._observe().admissible
        if recognised:
            if action.startswith("go to "):
                self.at = action.removeprefix("go to ")
            elif action.startswith("take "):
                self.holding = True
            elif action == "move alarmclock 1 to desk 1":
                won = Observation(text="You move the alarmclock 1 to the desk 1.", admissible=[])
                return StepOutcome(won, reward=1.0, done=True, action_recognised=True)
        return StepOutcome(self._observe(), reward=0.0, done=False, action_recognised=recognised)

    async def close_session(self, session_id: str) -> None:
        self.closed.append(session_id)

    def _observe(self) -> Observation:
        moves = ["go to sidetable 1", "go to desk 1", "inventory", "look"]
        if self.at == "sidetable 1" and not self.holding:
            return Observation(
                text="You arrive at sidetable 1. On the sidetable 1, you see a alarmclock 1.",
                admissible=[*moves, "take alarmclock 1 from sidetable 1"],
            )
        if self.holding:
            where = self.at or "the middle of the room"
            return Observation(
                text=f"You arrive at {where}.",
                admissible=[*moves, f"move alarmclock 1 to {self.at or 'sidetable 1'}"],
            )
        return Observation(
            text="You are in the middle of a room. You see a desk 1 and a sidetable 1.",
            admissible=moves,
        )


@dataclass(frozen=True)
class _Handle:
    session_id: str
    observation: Observation


@dataclass(frozen=True)
class ALFWorldTask:
    goal_index: int = 301
    instruction_text: str = GOAL
    split: str = "train_rl"


def alfworld_spec(**overrides) -> HarnessSpec:
    params = default_params("alfworld") | overrides
    return HarnessSpec(name="h0_alfworld", params=params, benchmark="alfworld")


async def test_an_episode_runs_end_to_end_on_the_alfworld_adapter():
    game = FakeGame()
    trajectory = await run_episode(
        ALFWorldTask(), alfworld_spec(), game, ScriptedSampler(EXPERT_PLAN)
    )
    assert trajectory.end_reason == END_COMPLETED
    assert trajectory.success
    assert trajectory.reward == 1.0
    assert trajectory.env_steps == 4
    assert game.actions == EXPERT_PLAN
    assert [turn.action_type for turn in trajectory.turns] == ["go", "take", "go", "move"]
    # Each label describes the observation the action produced, so picking the
    # alarmclock up shows as `carrying` from the turn after the `take`.
    assert [turn.page_type for turn in trajectory.turns] == [
        "at_objects",
        "carrying",
        "carrying",
        "",
    ]


async def test_the_fifty_step_budget_is_not_clamped_to_webshops_thirty():
    """The whole point of the per-benchmark table: 50 has to mean 50."""
    episode = Episode(ALFWorldTask(), alfworld_spec(), FakeGame())
    assert episode.max_steps == 50

    # A policy that never does anything useful should get all 50 steps.
    wasted = ["look"] * 60
    trajectory = await run_episode(
        ALFWorldTask(),
        alfworld_spec(max_unrecognised_streak=0),
        FakeGame(),
        ScriptedSampler(wasted),
    )
    assert trajectory.end_reason == END_STEP_BUDGET
    assert trajectory.env_steps == 50


async def test_the_policy_is_shown_the_commands_it_must_choose_from():
    episode = Episode(ALFWorldTask(), alfworld_spec(), FakeGame())
    decision = await episode.start()
    system = decision.messages[0]["content"]
    user = decision.messages[-1]["content"]

    assert GOAL in user
    assert "Task: " not in user, "the frozen task text already reads as a sentence"
    for command in ["go to sidetable 1", "go to desk 1", "inventory", "look"]:
        assert command in user
    assert "move <object> to <place>" in system


async def test_an_inadmissible_action_is_reported_rather_than_repaired():
    game = FakeGame()
    trajectory = await run_episode(
        ALFWorldTask(), alfworld_spec(), game, ScriptedSampler(["go to cabinet 99", *EXPERT_PLAN])
    )
    # It reached the game verbatim, and came back marked as refused, which is what
    # a hook needs in order to notice and correct it.
    assert game.actions[0] == "go to cabinet 99"
    assert trajectory.turns[0].action_recognised is False
    assert trajectory.runtime_signals()["unrecognised_actions"] == 1
    assert trajectory.success


@pytest.mark.parametrize("steps", [4, 30, 50])
async def test_the_editor_can_tune_the_budget_across_alfworlds_whole_range(steps):
    episode = Episode(ALFWorldTask(), alfworld_spec(max_steps=steps), FakeGame())
    assert episode.max_steps == steps

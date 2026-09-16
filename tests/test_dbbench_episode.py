"""The DBBench adapter driven through the real state machine."""

from __future__ import annotations

from dataclasses import dataclass, field

from duet.envs.dbbench.adapter import DBBenchAdapter
from duet.envs.dbbench.types import (
    PHASE_COMMITTED,
    PHASE_RESULT,
    PHASE_SCHEMA,
    Observation,
    StepOutcome,
)
from duet.harness.hooks import default_params, hard_max_steps
from duet.harness.spec import HarnessSpec
from duet.rollout.driver import run_episode
from duet.rollout.episode import Episode
from duet.rollout.sampler import ScriptedSampler
from duet.rollout.trajectory import END_COMPLETED, END_STEP_BUDGET

QUESTION = "VIE is the IATA for which city?"


@dataclass
class FakeDB:
    adapter = DBBenchAdapter()
    actions: list[str] = field(default_factory=list)
    closed: list[str] = field(default_factory=list)

    async def open_session(self, goal_index: int):
        return _Handle(
            session_id="db-1",
            observation=Observation(
                text="Tables:\n- `Airport Information` (`City` TEXT, `IATA` TEXT)",
                phase=PHASE_SCHEMA,
                tables=["Airport Information"],
                had_error=False,
            ),
        )

    async def step(self, session_id: str, action: str) -> StepOutcome:
        self.actions.append(action)
        if action.startswith("commit_final_answer"):
            won = "Vienna" in action
            return StepOutcome(
                Observation("Answer submitted.", PHASE_COMMITTED, ["Airport Information"], False),
                reward=1.0 if won else 0.0,
                done=True,
                action_recognised=True,
            )
        if action.startswith("execute_sql"):
            return StepOutcome(
                Observation("[('Vienna',)]", PHASE_RESULT, ["Airport Information"], False, 1),
                reward=0.0,
                done=False,
                action_recognised=True,
            )
        return StepOutcome(
            Observation("ignored", PHASE_SCHEMA, ["Airport Information"], False),
            reward=0.0,
            done=False,
            action_recognised=False,
        )

    async def close_session(self, session_id: str) -> None:
        self.closed.append(session_id)


@dataclass(frozen=True)
class _Handle:
    session_id: str
    observation: Observation


@dataclass(frozen=True)
class DBTask:
    goal_index: int = 4
    instruction_text: str = QUESTION
    split: str = "test"


def spec(**overrides) -> HarnessSpec:
    params = default_params("dbbench") | overrides
    return HarnessSpec(name="h0_dbbench", params=params, benchmark="dbbench")


async def test_an_episode_runs_end_to_end_on_the_dbbench_adapter():
    env = FakeDB()
    trajectory = await run_episode(
        DBTask(),
        spec(),
        env,
        ScriptedSampler(
            [
                "execute_sql[SELECT City FROM `Airport Information` WHERE IATA='VIE']",
                'commit_final_answer["Vienna"]',
            ]
        ),
    )
    assert trajectory.end_reason == END_COMPLETED
    assert trajectory.success
    assert trajectory.reward == 1.0
    assert trajectory.env_steps == 2
    assert [turn.action_type for turn in trajectory.turns] == ["execute_sql", "commit_final_answer"]
    assert [turn.page_type for turn in trajectory.turns] == [PHASE_RESULT, PHASE_COMMITTED]


async def test_the_twenty_step_budget_is_not_clamped_to_webshops_thirty():
    episode = Episode(DBTask(), spec(), FakeDB())
    assert episode.max_steps == 20
    assert episode.max_steps == hard_max_steps("dbbench")

    wasted = ["execute_sql[SELECT 1]"] * 40
    trajectory = await run_episode(
        DBTask(),
        spec(max_unrecognised_streak=0),
        FakeDB(),
        ScriptedSampler(wasted),
    )
    assert trajectory.end_reason == END_STEP_BUDGET
    assert trajectory.env_steps == 20


async def test_the_policy_is_shown_the_two_actions_it_must_use():
    episode = Episode(DBTask(), spec(), FakeDB())
    decision = await episode.start()
    system = decision.messages[0]["content"]
    assert "execute_sql" in system
    assert "commit_final_answer" in system
    user = decision.messages[-1]["content"]
    assert "Question:" in user
    assert "Airport Information" in user

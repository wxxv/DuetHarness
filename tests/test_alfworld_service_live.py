"""Integration tests against a running ALFWorld env service.

Skipped unless a service answers on /health. Start one in the `alfworld` conda
env, which is the whole reason this is a service:

    python -m duet.scripts.serve_alfworld --slots 8

These are the checks a fake game cannot make: that the real TextWorld agrees with
the wire contract, that the frozen split names the game the service opens, and
that the reward arrives through the whole chain. The broader sweep over task types
lives in `scripts/smoke_alfworld_service.py`; what is here is the behaviour a
regression would break silently.
"""

from __future__ import annotations

import asyncio
from dataclasses import replace

import httpx
import pytest

from duet.envs.alfworld.client import ALFWorldClient
from duet.envs.alfworld.tasks import load_gold_records, load_split
from duet.harness.h0 import initial_harness
from duet.rollout.driver import run_batch, run_episode
from duet.rollout.sampler import CallbackSampler, ScriptedSampler


def _service_ready(url: str = "http://127.0.0.1:8732") -> bool:
    try:
        return bool(httpx.get(f"{url}/health", timeout=3.0).json().get("ready"))
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _service_ready(), reason="no ALFWorld env service on :8732")


@pytest.fixture
async def client():
    async with ALFWorldClient() as handle:
        yield handle


@pytest.fixture
def gold():
    """One expert record and its task, from the RL split."""
    record = load_gold_records("train_rl")[0]
    task = {t.goal_index: t for t in load_split("train_rl")}[record["game_index"]]
    return record, task


async def test_health_reports_every_frozen_game(client):
    [health] = await client.health()
    assert health["ready"]
    assert health["num_games"] == 4027
    # Serialised by necessity, not by configuration. See the backend docstring.
    assert health["max_env_workers"] == 1


async def test_a_session_opens_on_the_requested_game(client, gold):
    _record, task = gold
    handle = await client.open_session(task.goal_index)
    try:
        # The frozen split and the live game must agree, or every reported score
        # is against a different task than the one recorded.
        assert handle.instruction_text == task.instruction_text
        assert handle.goal_index == task.goal_index
        # The opening observation is the room, with TextWorld's banner and its
        # restatement of the task removed.
        assert not handle.observation.text.startswith("-=")
        assert task.instruction_text not in handle.observation.text
        assert "you see" in handle.observation.text.lower()
        # Nothing is reachable at the start but navigation and the meta commands.
        verbs = {c.split()[0] for c in handle.observation.admissible}
        assert verbs <= {"go", "look", "inventory", "help"}
    finally:
        await client.close_session(handle.session_id)


async def test_the_expert_walkthrough_wins(client, gold):
    record, task = gold
    handle = await client.open_session(task.goal_index)
    try:
        observation = handle.observation
        outcome = None
        for raw in record["walkthrough"]:
            action = raw.strip().lower()
            assert action in observation.admissible, f"{action!r} not offered"
            outcome = await client.step(handle.session_id, action)
            assert outcome.action_recognised
            observation = outcome.observation
        assert outcome is not None and outcome.done
        assert outcome.reward == 1.0
        assert outcome.verbose_info["won"] is True
    finally:
        await client.close_session(handle.session_id)


async def test_an_inadmissible_command_is_reported_rather_than_repaired(client, gold):
    """The failure mode the harness exists to fix has to survive to the trajectory."""
    _record, task = gold
    handle = await client.open_session(task.goal_index)
    try:
        outcome = await client.step(handle.session_id, "take the mug from the table")
        assert not outcome.action_recognised
        assert outcome.reward == 0.0 and not outcome.done
        # The world did not move, so the same commands are still on offer.
        assert outcome.observation.admissible == handle.observation.admissible
    finally:
        await client.close_session(handle.session_id)


async def test_stepping_a_finished_session_is_refused(client, gold):
    record, task = gold
    handle = await client.open_session(task.goal_index)
    try:
        for raw in record["walkthrough"]:
            outcome = await client.step(handle.session_id, raw.strip().lower())
        assert outcome.done
        with pytest.raises(Exception, match="already finished"):
            await client.step(handle.session_id, "look")
    finally:
        await client.close_session(handle.session_id)


async def test_concurrent_sessions_on_the_same_game_are_independent(client, gold):
    """Phase-P needs K rollouts of one task, and each loads its own game."""
    _record, task = gold
    handles = await asyncio.gather(*(client.open_session(task.goal_index) for _ in range(4)))
    try:
        assert len({h.session_id for h in handles}) == 4
        assert all(h.instruction_text == task.instruction_text for h in handles)

        first_place = next(c for c in handles[0].observation.admissible if c.startswith("go to"))
        moved = await client.step(handles[0].session_id, first_place)
        # One session walking away must not move the others out of the doorway.
        still_home = await client.step(handles[1].session_id, "look")
        assert moved.observation.admissible != still_home.observation.admissible
    finally:
        await asyncio.gather(*(client.close_session(h.session_id) for h in handles))


async def test_closing_twice_is_harmless(client, gold):
    _record, task = gold
    handle = await client.open_session(task.goal_index)
    await client.close_session(handle.session_id)
    await client.close_session(handle.session_id)


async def test_an_unknown_game_is_refused(client):
    with pytest.raises(Exception, match="unknown goal_index"):
        await client.open_session(99999)


async def test_a_full_episode_runs_over_http(client, gold):
    """The whole stack: harness hooks, HTTP env, the game's own scoring."""
    record, task = gold
    plan = [a.strip().lower() for a in record["walkthrough"]]
    trajectory = await run_episode(task, initial_harness("alfworld"), client, ScriptedSampler(plan))

    assert trajectory.end_reason == "completed"
    assert trajectory.reward == 1.0
    assert trajectory.env_steps == len(plan)
    assert trajectory.hook_stats["fired"]["on_episode_start"] == 1
    assert trajectory.wall_seconds > 0


async def test_h0_tells_the_policy_when_the_game_refused_a_command(client, gold):
    """h_0's third hook, on the real game's real refusal."""
    _record, task = gold
    guidance: list[str] = []

    def decide(messages):
        text = messages[-1]["content"]
        if "ignored" in text:
            guidance.append(text)
        return "take the mug from the table"

    trajectory = await run_episode(
        task, initial_harness("alfworld"), client, CallbackSampler(decide)
    )
    assert trajectory.runtime_signals()["unrecognised_actions"] >= 2
    assert guidance, "h_0 should report an inadmissible command back to the policy"
    assert "exactly as it appears" in guidance[0]


async def test_a_concurrent_batch_completes_and_returns_every_lease(client):
    records = load_gold_records("train_rl")[:8]
    tasks_by_index = {t.goal_index: t for t in load_split("train_rl")}
    tasks = [tasks_by_index[r["game_index"]] for r in records]

    # A short budget on purpose: this is about leases coming back, and the full 50
    # steps of `look` would be 400 serialised env calls for nothing.
    spec = initial_harness("alfworld")
    spec = replace(spec, params={**spec.params, "max_steps": 5})

    trajectories = await run_batch(
        tasks,
        spec,
        client,
        ScriptedSampler(["look"]),
        concurrency=8,
    )
    assert len(trajectories) == 8
    assert [t.goal_index for t in trajectories] == [t.goal_index for t in tasks]
    assert all(t.end_reason != "error" for t in trajectories), [
        t.error for t in trajectories if t.error
    ]

    [health] = await client.health()
    assert health["slots_free"] == health["num_slots"], "every lease must come back"

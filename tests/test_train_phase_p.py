"""Turning a group of episodes into a policy gradient.

Two things here fail silently rather than loudly. A trace that picked up another
episode's turns still trains, still reports a loss, and credits one trajectory's
tokens with another's advantage. And a unit whose harness was drawn from the
history pool trains the policy against a runtime it will not be evaluated under,
which is intended -- but only at the rate $\\rho$ says.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from duet.rollout.sampler import TracingSampler, TurnSample
from duet.rollout.trajectory import END_ERROR, END_PURCHASED, Trajectory, Turn
from duet.train.phase_p import (
    Unit,
    bundle_data,
    bundle_metrics,
    draw_units,
    load_pool,
    run_unit,
)

PROMPT_LENGTH = 12
ACTIONS = ["search[end table]", "click[b09abcd001]", "click[blue]", "click[buy now]"]


# -- the token-level trace ----------------------------------------------------


class FakeRenderer:
    """Enough of a renderer to drive `TinkerSampler.sample` without a tokenizer."""

    def build_generation_prompt(self, messages):
        return SimpleNamespace(length=PROMPT_LENGTH + len(messages), chunks=())

    def get_stop_sequences(self):
        return []

    def parse_response(self, tokens):
        return {"content": ACTIONS[tokens[0] % len(ACTIONS)]}, None


class FakeSamplingClient:
    """Hands out the next action, after a delay that forces episodes to interleave.

    The delay is the point. Without it the event loop may run each episode to
    completion before starting the next, and a trace that leaked into its
    neighbour would still look correct.
    """

    def __init__(self, delay: float = 0.001) -> None:
        self.calls = 0
        self.delay = delay

    async def sample_async(self, *, prompt, num_samples, sampling_params):
        index = self.calls
        self.calls += 1
        await asyncio.sleep(self.delay)
        sequence = SimpleNamespace(
            tokens=[index % len(ACTIONS), 900 + index],
            logprobs=[-0.5, -0.25],
            stop_reason="stop",
        )
        return SimpleNamespace(sequences=[sequence], prompt_cache_hit_tokens=0)


async def test_a_trace_holds_exactly_the_turns_of_its_own_episode(task, h0):
    # `bundle_data` credits every turn in a trace with its trajectory's
    # advantage, so a trace one turn longer or shorter than its trajectory is
    # training on somebody else's episode.
    from tests.fake_env import FakeWebShopEnv

    sampler = TracingSampler(FakeSamplingClient(), FakeRenderer(), max_concurrency=8)
    env = FakeWebShopEnv()

    async def one():
        from duet.rollout.driver import run_episode

        with sampler.recording() as turns:
            trajectory = await run_episode(task, h0, env, sampler)
        return trajectory, turns

    drawn = await asyncio.gather(*(one() for _ in range(6)))

    assert len(drawn) == 6
    for trajectory, turns in drawn:
        assert len(turns) == trajectory.num_turns > 0
    assert sum(len(turns) for _, turns in drawn) == sampler.client.calls
    # No `TurnSample` may appear in two traces, which a shared list would cause.
    recorded = [id(turn) for _, turns in drawn for turn in turns]
    assert len(recorded) == len(set(recorded))


async def test_turns_drawn_outside_a_recording_block_are_discarded(task, h0):
    # Phase-E reruns share this sampler class. Recording unconditionally would
    # hold every prompt of a 2,300-episode round in memory for nobody.
    from duet.rollout.driver import run_episode
    from tests.fake_env import FakeWebShopEnv

    sampler = TracingSampler(FakeSamplingClient(delay=0.0), FakeRenderer())
    trajectory = await run_episode(task, h0, FakeWebShopEnv(), sampler)
    assert trajectory.num_turns > 0
    with sampler.recording() as turns:
        pass
    assert turns == []


def test_a_shared_gate_bounds_the_endpoint_rather_than_each_sampler():
    gate = asyncio.Semaphore(3)
    first = TracingSampler(FakeSamplingClient(), FakeRenderer(), gate=gate)
    second = TracingSampler(FakeSamplingClient(), FakeRenderer(), gate=gate)
    assert first._gate is second._gate is gate


# -- drawing the units -------------------------------------------------------


def some_tasks(count: int = 32):
    from duet.envs.webshop.tasks import TaskRef

    return [
        TaskRef(goal_index=1500 + index, instruction_text=f"buy thing {index}", split="train")
        for index in range(count)
    ]


def test_rho_of_one_never_leaves_this_rounds_harness(h0, h_empty):
    units = draw_units(some_tasks(), h0, [h_empty], count=12, rho=1.0, seed=0)
    assert len(units) == 12
    assert not any(unit.from_history for unit in units)
    assert {unit.spec.fingerprint() for unit in units} == {h0.fingerprint()}


def test_rho_of_zero_sends_every_unit_to_the_history_pool(h0, h_empty):
    units = draw_units(some_tasks(), h0, [h_empty], count=12, rho=0.0, seed=0)
    assert all(unit.from_history for unit in units)
    assert {unit.spec.fingerprint() for unit in units} == {h_empty.fingerprint()}


def test_a_middling_rho_mixes_both_and_flags_which_is_which(h0, h_empty):
    units = draw_units(some_tasks(64), h0, [h_empty], count=64, rho=0.75, seed=7)
    history = [unit for unit in units if unit.from_history]
    assert 0 < len(history) < len(units)
    # The flag has to agree with the harness actually used, or the report's
    # account of the mix is decorative.
    assert all(unit.spec.fingerprint() == h_empty.fingerprint() for unit in history)
    assert all(
        unit.spec.fingerprint() == h0.fingerprint() for unit in units if not unit.from_history
    )


def test_no_task_is_drawn_twice(h0):
    units = draw_units(some_tasks(20), h0, [h0], count=20, rho=1.0, seed=3)
    indices = [unit.task.goal_index for unit in units]
    assert len(set(indices)) == len(indices) == 20


def test_the_same_seed_draws_the_same_units(h0, h_empty):
    first = draw_units(some_tasks(), h0, [h_empty], count=16, rho=0.5, seed=11)
    second = draw_units(some_tasks(), h0, [h_empty], count=16, rho=0.5, seed=11)
    assert [unit.to_dict() for unit in first] == [unit.to_dict() for unit in second]


def test_more_units_than_tasks_is_refused_rather_than_silently_reusing_tasks(h0):
    with pytest.raises(ValueError):
        draw_units(some_tasks(8), h0, [h0], count=9, rho=1.0, seed=0)


def test_rho_outside_zero_to_one_is_refused(h0):
    with pytest.raises(ValueError):
        draw_units(some_tasks(), h0, [h0], count=4, rho=1.5, seed=0)


# -- the harness pool --------------------------------------------------------


def test_the_pool_is_a_set_by_behaviour_not_by_how_it_was_reached():
    # Omega is deduplicated by value in §3.2. A round that installed a no-op
    # would otherwise add a member and dilute the uniform draw.
    pool = load_pool(["h0", "h0", "empty"])
    assert len(pool) == 2
    assert len({spec.fingerprint() for spec in pool}) == 2


def test_an_empty_pool_is_refused():
    # Falling back to rho=1 here would silently drop the one mechanism that keeps
    # the policy from binding to the newest harness.
    with pytest.raises(ValueError):
        load_pool([])


# -- credit assignment -------------------------------------------------------


def a_trajectory(reward: float, *, turns: int = 3, end_reason: str = END_PURCHASED, unrecognised: int = 0):
    return Trajectory(
        goal_index=1500,
        instruction_text="buy a thing",
        harness_name="h0",
        harness_fingerprint="abc123",
        turns=[
            Turn(
                index=index,
                raw_response=ACTIONS[index % len(ACTIONS)],
                action=ACTIONS[index % len(ACTIONS)],
                action_type="click",
                action_recognised=index >= unrecognised,
            )
            for index in range(turns)
        ],
        reward=reward,
        success=reward >= 1.0,
        end_reason=end_reason,
        env_steps=turns,
    )


def a_trace(turns: int, *, trainable: bool = True):
    import tinker

    prompt = tinker.ModelInput.from_ints(list(range(PROMPT_LENGTH)))
    return [
        TurnSample(
            prompt=prompt,
            tokens=[100 + index, 200 + index],
            logprobs=[-0.5, -0.25] if trainable else [],
        )
        for index in range(turns)
    ]


def a_row(rewards, advantages, *, turns: int = 3, from_history: bool = False, errored: int = 0, unit_task=None):
    from duet.harness.h0 import initial_harness

    unit = Unit(
        index=0,
        task=unit_task or some_tasks(1)[0],
        spec=initial_harness(),
        from_history=from_history,
    )
    return {
        "unit": unit,
        "trajectories": [a_trajectory(reward, turns=turns) for reward in rewards],
        "traces": [a_trace(turns) for _ in rewards],
        "advantages": list(advantages),
        "errored": errored,
    }


def test_every_turn_of_an_episode_carries_that_episodes_advantage():
    # The verifier scores a purchase, not a click. Splitting the advantage across
    # turns, or crediting only the last one, would both be claims about which
    # turn mattered that nothing here can support.
    rows = [a_row([1.0, 0.0], [1.0, -1.0], turns=3)]
    data, counts = bundle_data(rows, max_length=4096)

    assert counts["episodes"] == 2
    assert counts["turns"] == 6
    assert counts["trained"] == 6
    assert len(data) == 6

    credited = []
    for datum in data:
        advantages = datum.loss_fn_inputs["advantages"].to_torch().tolist()
        mask = datum.loss_fn_inputs["mask"].to_torch().tolist()
        # Only the completion is credited; the prompt is what the policy was
        # shown, not what it decided.
        assert set(advantages[: PROMPT_LENGTH - 1]) == {0.0}
        assert set(mask[: PROMPT_LENGTH - 1]) == {0.0}
        credited.append(set(advantages[PROMPT_LENGTH - 1 :]))

    assert credited[:3] == [{1.0}] * 3
    assert credited[3:] == [{-1.0}] * 3


def test_a_unit_whose_episodes_all_scored_the_same_contributes_nothing():
    # Its advantages are zero by construction, so the forward pass over every
    # turn of every episode would buy an exactly zero gradient.
    rows = [a_row([0.0, 0.0, 0.0], [0.0, 0.0, 0.0])]
    data, counts = bundle_data(rows, max_length=4096)
    assert data == []
    assert counts["flat_units"] == 1
    assert counts["trained"] == 0
    # The episodes were still paid for, so they are still counted.
    assert counts["episodes"] == 3


def test_a_turn_without_logprobs_cannot_be_trained_on():
    rows = [a_row([1.0, 0.0], [1.0, -1.0], turns=2)]
    rows[0]["traces"] = [a_trace(2, trainable=False), a_trace(2)]
    data, counts = bundle_data(rows, max_length=4096)
    assert counts["untrainable"] == 2
    assert counts["trained"] == 2
    assert len(data) == 2


def test_a_turn_longer_than_the_budget_is_dropped_rather_than_truncated():
    rows = [a_row([1.0, 0.0], [1.0, -1.0], turns=2)]
    data, counts = bundle_data(rows, max_length=PROMPT_LENGTH + 1)
    assert data == []
    assert counts["too_long"] == 4


# -- what a bundle reports ---------------------------------------------------


def test_the_report_accounts_for_the_harness_mix_and_the_protocol():
    rows = [
        a_row([1.0, 0.0], [1.0, -1.0], turns=3, from_history=False),
        a_row([0.5, 0.5], [0.0, 0.0], turns=3, from_history=True, errored=1),
    ]
    metrics = bundle_metrics(rows)
    assert metrics["units"] == 2
    assert metrics["episodes"] == 4
    assert metrics["from_history"] == 1
    assert metrics["errored"] == 1
    assert metrics["reward_mean"] == pytest.approx(0.5)
    assert metrics["success_rate"] == pytest.approx(0.25)
    # Ranked per unit, then averaged: 1.0 from the first, 0.5 from the second.
    assert metrics["best_of_k"] == pytest.approx(0.75)
    assert metrics["turns_mean"] == pytest.approx(3.0)


def test_unrecognised_actions_are_reported_because_this_phase_can_lose_them():
    # The policy is not cold-started, so its grip on the action protocol is
    # something GRPO can spend as well as build, and the shaped reward will not
    # always say so.
    rows = [a_row([1.0, 0.0], [1.0, -1.0], turns=4)]
    rows[0]["trajectories"] = [
        a_trajectory(1.0, turns=4, unrecognised=0),
        a_trajectory(0.0, turns=4, unrecognised=2),
    ]
    metrics = bundle_metrics(rows)
    assert metrics["unrecognised_mean"] == pytest.approx(1.0)


# -- rolling out one unit ----------------------------------------------------


async def test_an_episode_that_broke_on_infrastructure_leaves_the_group(h0, monkeypatch):
    # A lost env lease is not something the policy did. Scoring it zero would
    # rank the actions leading up to it below actions that merely lost, and
    # keeping it in the group would shift the baseline the rest are ranked on.
    rewards = iter([0.8, 0.2, None, 0.5])

    async def flaky(task, spec, env, sampler, **kwargs):
        reward = next(rewards)
        if reward is None:
            return a_trajectory(0.0, turns=1, end_reason=END_ERROR)
        return a_trajectory(reward, turns=1)

    monkeypatch.setattr("duet.train.phase_p.run_episode", flaky)
    unit = Unit(index=0, task=some_tasks(1)[0], spec=h0, from_history=False)
    row = await run_unit(
        unit,
        object(),
        _NullTracer(),
        k=4,
        episodes=asyncio.Semaphore(4),
        max_context_tokens=4096,
    )

    assert row["errored"] == 1
    assert len(row["trajectories"]) == 3
    assert len(row["advantages"]) == 3
    # Normalised over the three survivors, so they sum to zero among themselves.
    assert sum(row["advantages"]) == pytest.approx(0.0)


class _NullTracer:
    """A tracer for tests that monkeypatch `run_episode` away entirely."""

    from contextlib import contextmanager

    @contextmanager
    def recording(self):
        yield []

    def count_tokens(self, messages):
        return 0

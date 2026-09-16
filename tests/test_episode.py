"""The episode state machine, driven by scripted samplers instead of a model."""

from __future__ import annotations

import pytest

from duet.envs.webshop.adapter import WebShopAdapter, parse_action
from duet.harness.h0 import empty_harness, initial_harness
from duet.harness.patch import Patch, apply_patch
from duet.harness.spec import HarnessSpec, HookEntry
from duet.rollout.driver import batch_performance, batch_success_rate, run_batch, run_episode
from duet.rollout.episode import Decision, Episode, EpisodeFinished
from duet.rollout.sampler import CallbackSampler, ScriptedSampler
from duet.rollout.trajectory import (
    END_PURCHASED,
    END_STEP_BUDGET,
    END_UNRECOGNISED,
)

WINNING = ["search[small end table]", "click[b09abcd001]", "click[blue]", "click[buy now]"]


def _with(spec: HarnessSpec, hook: str, code: str, hook_id: str = "t.hook") -> HarnessSpec:
    updated, _ = apply_patch(
        Patch.from_dict({"actions": [{"type": "add_hook", "hook": hook, "hook_id": hook_id, "code": code}]}),
        spec,
    )
    return updated


def _set(spec: HarnessSpec, key: str, value: int) -> HarnessSpec:
    updated, _ = apply_patch(
        Patch.from_dict({"actions": [{"type": "set_param", "key": key, "value": value}]}), spec
    )
    return updated


# -- action parsing ----------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("search[red shoes]", "search[red shoes]"),
        ("click[Buy Now]", "click[Buy Now]"),
        ("Action: search[red shoes]", "search[red shoes]"),
        ("I should look for shoes.\n\nsearch[red   shoes]\n", "search[red shoes]"),
        ("```\nclick[b09abcd001]\n```", "click[b09abcd001]"),
        ("SEARCH[Red Shoes]", "search[Red Shoes]"),
        # A response that deliberates aloud ends on its decision.
        ("Maybe search[shoes], but actually click[buy now]", "click[buy now]"),
        ("no action here", None),
        ("search[]", None),
        ("", None),
    ],
)
def test_parses_one_action_out_of_prose(raw, expected):
    assert parse_action(raw) == expected


# -- happy path --------------------------------------------------------------


async def test_a_winning_episode_scores_and_closes_its_session(task, env, h0):
    trajectory = await run_episode(task, h0, env, ScriptedSampler(WINNING))
    assert trajectory.end_reason == END_PURCHASED
    assert trajectory.success and trajectory.reward == 1.0
    assert trajectory.env_steps == 4
    assert env.closed, "the session lease must be returned"
    assert trajectory.harness_fingerprint == h0.fingerprint()


async def test_buying_without_selecting_the_option_scores_partial_credit(task, env, h0):
    trajectory = await run_episode(
        task, h0, env, ScriptedSampler(["search[table]", "click[b09abcd001]", "click[buy now]"])
    )
    assert trajectory.end_reason == END_PURCHASED
    assert not trajectory.success
    assert trajectory.reward == 0.0
    # This is exactly the gap h0 leaves open for the editor.
    assert trajectory.verifier_info["r_option"] == 0.0
    assert trajectory.verifier_info["r_type"] == 1.0


async def test_the_prompt_carries_the_protocol_the_instruction_and_the_page(task, env, h_empty):
    sampler = ScriptedSampler(WINNING)
    await run_episode(task, h_empty, env, sampler)
    first = sampler.calls[0]
    assert first[0]["role"] == "system"
    assert "search[query]" in first[0]["content"]
    assert task.instruction_text in first[1]["content"]
    assert "Observation:" in first[-1]["content"]


async def test_history_replays_both_sides_of_every_past_turn(task, env, h_empty):
    """The policy must see the observations its past actions produced.

    Replaying only its own actions would leave it blind to what happened, which
    is the difference between an agent and a text generator.
    """
    sampler = ScriptedSampler(WINNING)
    await run_episode(task, h_empty, env, sampler)
    assert [len(call) for call in sampler.calls] == [2, 4, 6, 8]

    last = sampler.calls[-1]
    assert [m["role"] for m in last] == [
        "system", "user", "assistant", "user", "assistant", "user", "assistant", "user"
    ]
    assert [m["content"] for m in last if m["role"] == "assistant"] == WINNING[:3]
    # The instruction survives in the first user turn, and the results page the
    # first search produced is replayed with it.
    assert task.instruction_text in last[1]["content"]
    assert "Total results" in last[3]["content"]


# -- budgets -----------------------------------------------------------------


async def test_the_step_budget_ends_the_episode(task, env, h_empty):
    spec = _set(h_empty, "max_steps", 4)
    trajectory = await run_episode(task, spec, env, ScriptedSampler(["search[table]"]))
    assert trajectory.end_reason == END_STEP_BUDGET
    assert trajectory.env_steps == 4
    assert trajectory.reward == 0.0


async def test_repeated_unparseable_output_abandons_the_episode(task, env, h_empty):
    spec = _set(h_empty, "max_unrecognised_streak", 2)
    trajectory = await run_episode(task, spec, env, ScriptedSampler(["I refuse to act"]))
    assert trajectory.end_reason == END_UNRECOGNISED
    # No env step was spent on output the environment never saw.
    assert trajectory.env_steps == 0
    assert trajectory.num_turns == 2


async def test_an_unparseable_response_is_reprompted_with_the_grammar(task, env, h_empty):
    sampler = ScriptedSampler(["thinking...", "search[table]", "click[b09abcd001]", "click[blue]", "click[buy now]"])
    trajectory = await run_episode(task, _set(h_empty, "max_unrecognised_streak", 0), env, sampler)
    assert "not a valid action" in sampler.calls[1][-1]["content"]
    assert trajectory.success


async def test_an_unavailable_action_is_recorded_but_still_costs_a_step(task, env, h_empty):
    # The streak guard is disabled here so the step budget is what ends it; the
    # guard itself is covered separately.
    spec = _set(_set(h_empty, "max_steps", 4), "max_unrecognised_streak", 0)
    trajectory = await run_episode(task, spec, env, ScriptedSampler(["click[nonexistent button]"]))
    assert trajectory.end_reason == END_STEP_BUDGET
    assert trajectory.env_steps == 4
    assert trajectory.runtime_signals()["unrecognised_actions"] == 4
    assert trajectory.runtime_signals()["repeated_actions"] == 3


async def test_the_unrecognised_streak_guard_stops_a_wasted_episode(task, env, h_empty):
    spec = _set(h_empty, "max_steps", 30)
    assert spec.param("max_unrecognised_streak") == 3
    trajectory = await run_episode(task, spec, env, ScriptedSampler(["click[nonexistent button]"]))
    assert trajectory.end_reason == END_UNRECOGNISED
    assert trajectory.env_steps == 3


async def test_the_context_budget_ends_the_episode(task, env, h_empty):
    trajectory = await run_episode(
        task,
        h_empty,
        env,
        ScriptedSampler(WINNING),
        token_counter=lambda messages: 10_000,
        max_context_tokens=100,
    )
    assert trajectory.end_reason == "context_budget_exhausted"
    assert trajectory.num_turns == 0


async def test_history_truncation_drops_the_middle_not_the_instruction(task, env, h_empty):
    spec = _set(h_empty, "max_history_turns", 1)
    sampler = ScriptedSampler(WINNING)
    await run_episode(task, spec, env, sampler)
    last = sampler.calls[-1]
    assert [m["role"] for m in last] == ["system", "user", "assistant", "user", "user"]
    assert task.instruction_text in last[1]["content"]
    assert "2 earlier turn(s) omitted" in last[3]["content"]
    # The current page is still the final user turn.
    assert "What is your next action?" in last[-1]["content"]


async def test_observation_truncation_respects_the_param(task, env, h_empty):
    spec = _set(h_empty, "max_obs_chars", 200)
    sampler = ScriptedSampler(WINNING)
    await run_episode(task, spec, env, sampler)
    results_prompt = sampler.calls[1][-1]["content"]
    assert "observation truncated to 200 characters" in results_prompt


# -- hook effects ------------------------------------------------------------


async def test_inject_guidance_at_episode_start_lands_in_the_system_message(task, env, h_empty):
    spec = _with(
        h_empty,
        "on_episode_start",
        'def hook(ctx, nb):\n    return {"kind": "inject_guidance", "message": "Prefer cheap products."}\n',
    )
    sampler = ScriptedSampler(WINNING)
    await run_episode(task, spec, env, sampler)
    assert "Prefer cheap products." in sampler.calls[0][0]["content"]


async def test_normalize_action_rewrites_what_reaches_the_environment(task, env, h_empty):
    spec = _with(
        h_empty,
        "on_before_action",
        'def hook(ctx, nb):\n'
        '    if ctx["action"]["type"] != "search":\n'
        "        return None\n"
        '    return {"kind": "normalize_action", "action": "search[end table]"}\n',
    )
    await run_episode(task, spec, env, ScriptedSampler(["search[whatever]", "click[b09abcd001]"]))
    assert env.actions[0] == "search[end table]"


async def test_block_and_reprompt_withholds_the_action_and_re_asks(task, env, h_empty):
    """The buy-now guard h0 deliberately lacks, added as a patch."""
    spec = _with(
        h_empty,
        "on_before_commit",
        'def hook(ctx, nb):\n'
        '    if "you have selected" in ctx["observation"]["text"].lower():\n'
        "        return None\n"
        '    return {"kind": "block_and_reprompt", "message": "Select the required variant first."}\n',
    )
    sampler = ScriptedSampler(
        ["search[table]", "click[b09abcd001]", "click[buy now]", "click[blue]", "click[buy now]"]
    )
    trajectory = await run_episode(task, spec, env, sampler)
    assert "click[buy now]" not in env.actions[:3]
    assert "Select the required variant first." in sampler.calls[3][-1]["content"]
    assert trajectory.success
    assert trajectory.runtime_signals()["blocked_actions"] == 1


async def test_a_hook_that_always_blocks_cannot_stall_the_episode(task, env, h_empty):
    spec = _set(
        _with(
            h_empty,
            "on_before_action",
            'def hook(ctx, nb):\n    return {"kind": "block_and_reprompt", "message": "no"}\n',
        ),
        "max_blocks",
        2,
    )
    trajectory = await run_episode(task, spec, env, ScriptedSampler(WINNING))
    assert trajectory.end_reason != "error"
    assert trajectory.runtime_signals()["blocked_actions"] == 2
    # Once the block budget is spent the actions go through.
    assert env.actions


async def test_transform_context_replaces_the_observation(task, env, h_empty):
    spec = _with(
        h_empty,
        "on_after_feedback",
        'def hook(ctx, nb):\n    return {"kind": "transform_context", "observation": "COMPRESSED PAGE"}\n',
    )
    sampler = ScriptedSampler(WINNING)
    await run_episode(task, spec, env, sampler)
    assert "COMPRESSED PAGE" in sampler.calls[1][-1]["content"]


async def test_a_crashing_hook_leaves_the_episode_intact(task, env, h_empty):
    spec = _with(h_empty, "on_before_decision", 'def hook(ctx, nb):\n    return ctx["nope"]["deeper"]\n')
    trajectory = await run_episode(task, spec, env, ScriptedSampler(WINNING))
    assert trajectory.success
    assert trajectory.hook_stats["failures"]["on_before_decision:error"] >= 1
    assert trajectory.hook_stats["effects"] == {}


async def test_a_hook_that_overruns_its_budget_leaves_the_episode_intact(task, env, h_empty):
    spec = _with(
        h_empty,
        "on_before_decision",
        "def hook(ctx, nb):\n"
        "    total = 0\n"
        "    for i in range(999999):\n"
        "        total = total + i\n"
        '    return {"kind": "inject_guidance", "message": str(total)}\n',
    )
    trajectory = await run_episode(task, spec, env, ScriptedSampler(WINNING))
    assert trajectory.success
    assert trajectory.hook_stats["failures"]["on_before_decision:timeout"] >= 1


async def test_hook_overhead_is_measured(task, env, h0):
    trajectory = await run_episode(task, h0, env, ScriptedSampler(WINNING))
    stats = trajectory.hook_stats
    assert stats["fired"]["on_episode_start"] == 1
    assert stats["fired"]["on_before_decision"] == 4
    assert stats["overhead_ms"] > 0
    assert stats["per_hook_effects"]["h0.strategy"] == 1


async def test_hooks_at_the_same_point_fire_in_installation_order(task, env, h_empty):
    spec = HarnessSpec(
        name="two",
        hooks=(
            HookEntry(
                hook_id="first",
                hook="on_episode_start",
                code='def hook(ctx, nb):\n    return {"kind": "inject_guidance", "message": "FIRST"}\n',
            ),
            HookEntry(
                hook_id="second",
                hook="on_episode_start",
                code='def hook(ctx, nb):\n    return {"kind": "inject_guidance", "message": "SECOND"}\n',
            ),
        ),
        params=h_empty.params,
    )
    sampler = ScriptedSampler(WINNING)
    await run_episode(task, spec, env, sampler)
    system = sampler.calls[0][0]["content"]
    assert system.index("FIRST") < system.index("SECOND")


# -- h0 behaviour ------------------------------------------------------------


async def test_h0_warns_when_the_environment_ignored_an_action(task, env, h0):
    sampler = ScriptedSampler(["click[not a real button]", "search[table]", "click[b09abcd001]", "click[blue]", "click[buy now]"])
    trajectory = await run_episode(task, h0, env, sampler)
    assert "ignored click[not a real button]" in sampler.calls[1][-1]["content"]
    assert trajectory.success


async def test_h0_nudges_a_stalled_policy(task, env, h0):
    # A generous step budget, so the stall nudge is what fires rather than h0's
    # separate "you are running out of actions" branch.
    spec = _set(_set(h0, "max_steps", 20), "max_unrecognised_streak", 0)
    sampler = ScriptedSampler(["click[nope]"])
    await run_episode(task, spec, env, sampler)
    assert "has not changed" in sampler.calls[2][-1]["content"]


async def test_h0_pushes_for_a_purchase_when_the_budget_runs_low(task, env, h0):
    spec = _set(_set(h0, "max_steps", 6), "max_unrecognised_streak", 0)
    sampler = ScriptedSampler(["click[nope]"])
    await run_episode(task, spec, env, sampler)
    assert "actions remain" in sampler.calls[-1][-1]["content"]


async def test_h0_does_not_stop_a_premature_buy(task, env, h0):
    """The intentional gap, asserted so a future edit to h0 cannot hide it.

    If h0 ever starts blocking this, Phase-E loses its most obvious improvement
    and the reward signal gets much sparser.
    """
    trajectory = await run_episode(
        task, h0, env, ScriptedSampler(["search[table]", "click[b09abcd001]", "click[buy now]"])
    )
    assert trajectory.end_reason == END_PURCHASED
    assert trajectory.runtime_signals()["blocked_actions"] == 0
    assert not trajectory.success


# -- state machine contract --------------------------------------------------


async def test_the_episode_never_samples_for_itself(task, env, h0):
    """The property that lets Phase-P, Phase-E and eval share this code."""
    episode = Episode(task, h0, env)
    state = await episode.start()
    assert isinstance(state, Decision)
    for action in WINNING:
        assert isinstance(state, Decision)
        state = await episode.submit(action)
    assert isinstance(state, EpisodeFinished)
    assert state.trajectory.success
    await episode.aclose()


async def test_submitting_after_the_end_is_inert(task, env, h0):
    episode = Episode(task, h0, env)
    await episode.start()
    for action in WINNING:
        await episode.submit(action)
    again = await episode.submit("click[buy now]")
    assert isinstance(again, EpisodeFinished)
    assert again.trajectory.env_steps == 4
    await episode.aclose()


async def test_an_env_failure_is_recorded_not_raised(task, h0):
    class Broken:
        adapter = WebShopAdapter()

        async def open_session(self, goal_index):
            raise RuntimeError("service is down")

        async def step(self, session_id, action):
            raise AssertionError("unreachable")

        async def close_session(self, session_id):
            return None

    trajectory = await run_episode(task, h0, Broken(), ScriptedSampler(WINNING))
    assert trajectory.end_reason == "error"
    assert "service is down" in (trajectory.error or "")


# -- batches -----------------------------------------------------------------


async def test_a_batch_reports_mean_reward_and_success(task, h0):
    from tests.fake_env import FakeWebShopEnv

    tasks = [task, task, task]
    env = FakeWebShopEnv()

    def decide(messages):
        # A reactive policy, so different tasks can end differently.
        last = messages[-1]["content"]
        if "Buy Now" in last and "You have selected" in last:
            return "click[buy now]"
        if "Buy Now" in last:
            return "click[blue]"
        if "b09abcd001" in last:
            return "click[b09abcd001]"
        return "search[small end table]"

    trajectories = await run_batch(tasks, h0, env, CallbackSampler(decide), concurrency=3)
    assert len(trajectories) == 3
    assert batch_performance(trajectories) == 1.0
    assert batch_success_rate(trajectories) == 1.0
    assert all(t.end_reason == END_PURCHASED for t in trajectories)


async def test_batch_order_is_preserved(h0):
    from duet.envs.webshop.tasks import TaskRef
    from tests.fake_env import FakeWebShopEnv

    tasks = [TaskRef(goal_index=i, instruction_text=f"task {i}", split="dev") for i in range(6)]
    trajectories = await run_batch(
        tasks, h0, FakeWebShopEnv(), ScriptedSampler(WINNING), concurrency=4
    )
    assert [t.goal_index for t in trajectories] == list(range(6))

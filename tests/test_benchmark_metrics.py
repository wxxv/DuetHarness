"""Reporting a benchmark's episodes in that benchmark's own terms.

Before the adapter supplied the per-benchmark slice, `runtime_signals` counted
searches and clicks and asked whether a product page had been reached. Aggregating
an ALFWorld batch therefore raised `KeyError: 'searches'` in the evidence packet,
which is the input to Phase-E -- so the whole point of these tests is the pair of
claims that WebShop's numbers are untouched and ALFWorld's now exist.
"""

from __future__ import annotations

import pytest

from duet.eval.report import (
    FAILURE_INCOMPLETE,
    FAILURE_MISSING_OPTION,
    FAILURE_NO_PURCHASE,
    SUCCESS,
    classify,
    format_report,
    go_no_go,
    summarise,
)
from duet.phase_e.packet import build_packet
from duet.rollout.trajectory import END_COMPLETED, END_PURCHASED, END_STEP_BUDGET, Trajectory, Turn


def webshop_turns() -> list[Turn]:
    return [
        Turn(
            index=0,
            raw_response="search[mug]",
            action="search[mug]",
            action_type="search",
            action_recognised=True,
            page_type="search_results",
        ),
        Turn(
            index=1,
            raw_response="click[b01]",
            action="click[b01]",
            action_type="click",
            action_recognised=True,
            page_type="item_page",
        ),
        Turn(
            index=2,
            raw_response="click[buy now]",
            action="click[buy now]",
            action_type="click",
            action_recognised=True,
            page_type="done",
            done=True,
        ),
    ]


def alfworld_turns() -> list[Turn]:
    return [
        Turn(
            index=0,
            raw_response="go to desk 1",
            action="go to desk 1",
            action_type="go",
            action_recognised=True,
            page_type="at_objects",
        ),
        Turn(
            index=1,
            raw_response="look",
            action="look",
            action_type="look",
            action_recognised=True,
            page_type="at_objects",
        ),
        Turn(
            index=2,
            raw_response="take mug 1 from desk 1",
            action="take mug 1 from desk 1",
            action_type="take",
            action_recognised=True,
            page_type="carrying",
        ),
        Turn(
            index=3,
            raw_response="put the mug down",
            action="put the mug down",
            action_type="put",
            action_recognised=False,
            page_type="carrying",
        ),
        Turn(
            index=4,
            raw_response="move mug 1 to sinkbasin 1",
            action="move mug 1 to sinkbasin 1",
            action_type="move",
            action_recognised=True,
            page_type="carrying",
            done=True,
        ),
    ]


def a_trajectory(benchmark: str, *, reward: float = 1.0, end_reason: str | None = None):
    turns = webshop_turns() if benchmark == "webshop" else alfworld_turns()
    return Trajectory(
        goal_index=1,
        benchmark=benchmark,
        instruction_text="do the thing",
        harness_name="h0",
        harness_fingerprint="abcd",
        turns=turns,
        reward=reward,
        success=reward >= 1.0,
        end_reason=end_reason or (END_PURCHASED if benchmark == "webshop" else END_COMPLETED),
        env_steps=len(turns),
        verifier_info={"r_type": 1.0, "r_att": 1.0, "r_option": 1.0, "r_price": 1.0}
        if benchmark == "webshop"
        else {"won": reward >= 1.0},
    )


# -- what WebShop reports, unchanged -----------------------------------------


def test_webshop_signals_keep_their_names_and_values():
    """Every report under `runs/` was written with these keys."""
    signals = a_trajectory("webshop").runtime_signals()
    assert signals["searches"] == 1
    assert signals["clicks"] == 2
    assert signals["reached_item_page"] is True
    assert signals["pages_visited"] == ["done", "item_page", "search_results"]
    # And the generic half is still there.
    assert signals["turns"] == 3
    assert signals["unrecognised_actions"] == 0
    assert signals["end_reason"] == END_PURCHASED


def test_a_trajectory_defaults_to_webshop():
    """Trajectories recorded before ALFWorld existed carry no benchmark field."""
    payload = a_trajectory("webshop").to_dict()
    del payload["benchmark"]
    assert Trajectory.from_dict(payload).benchmark == "webshop"
    assert "searches" in Trajectory.from_dict(payload).runtime_signals()


# -- what ALFWorld reports ---------------------------------------------------


def test_alfworld_signals_describe_alfworld():
    signals = a_trajectory("alfworld").runtime_signals()
    assert signals["navigations"] == 1
    assert signals["takes"] == 1
    assert signals["placements"] == 1
    assert signals["carried_something"] is True
    assert signals["phases_visited"] == ["at_objects", "carrying"]
    assert "searches" not in signals and "reached_item_page" not in signals


def test_commands_that_only_look_around_are_counted_separately():
    """They are admissible every turn, cost a step, and change nothing.

    Not visible in any generic counter: the action is recognised, so it is not a
    refusal, and `repeated_actions` sees only exact repeats.
    """
    signals = a_trajectory("alfworld").runtime_signals()
    assert signals["looking_around"] == 1
    assert signals["unrecognised_actions"] == 1, "the inadmissible action is still reported"


def test_an_episode_that_never_picked_anything_up_says_so():
    trajectory = a_trajectory("alfworld", reward=0.0, end_reason=END_STEP_BUDGET)
    trajectory.turns = [t for t in trajectory.turns if t.page_type != "carrying"]
    assert trajectory.runtime_signals()["carried_something"] is False


# -- the aggregators ---------------------------------------------------------


@pytest.mark.parametrize("benchmark", ["webshop", "alfworld"])
def test_the_evidence_packet_aggregates_either_benchmark(benchmark):
    """This is the call that used to raise KeyError on an ALFWorld batch."""
    signals = build_packet([a_trajectory(benchmark) for _ in range(3)]).signals
    if benchmark == "webshop":
        assert signals["searches_mean"] == 1.0
        assert signals["reached_item_page_rate"] == 1.0
    else:
        assert signals["navigations_mean"] == 1.0
        assert signals["carried_something_rate"] == 1.0
        assert "searches_mean" not in signals


def test_webshops_packet_keys_are_in_the_order_the_editor_saw():
    """The packet becomes prompt text, so its shape is part of the experiment."""
    packet = build_packet([a_trajectory("webshop") for _ in range(2)])
    assert list(packet.signals) == [
        "turns_mean",
        "env_steps_mean",
        "searches_mean",
        "clicks_mean",
        "unrecognised_actions_mean",
        "blocked_actions_mean",
        "repeated_actions_mean",
        "reached_item_page_rate",
        "episodes_with_unrecognised_actions",
        "episodes_with_repeated_actions",
    ]


def test_webshops_per_episode_signal_line_is_unchanged():
    """It is rendered with `repr` into the prompt, so its order is prompt text."""
    [trace] = build_packet([a_trajectory("webshop")]).traces
    assert list(trace.signals) == [
        "searches",
        "clicks",
        "unrecognised_actions",
        "blocked_actions",
        "repeated_actions",
        "reached_item_page",
        "pages_visited",
    ]


def test_alfworlds_per_episode_signal_line_reads_in_the_same_shape():
    [trace] = build_packet([a_trajectory("alfworld")]).traces
    assert list(trace.signals) == [
        "navigations",
        "takes",
        "placements",
        "looking_around",
        "unrecognised_actions",
        "blocked_actions",
        "repeated_actions",
        "carried_something",
        "phases_visited",
    ]


def test_which_episodes_the_editor_is_shown_uses_the_benchmarks_own_progress_flag():
    """Trajectories are ranked by trouble, and 'made no progress' is the heaviest.

    On ALFWorld that used to raise `KeyError: 'reached_item_page'` before the
    ranking asked the adapter what progress means.
    """
    stuck = a_trajectory("alfworld", reward=0.0, end_reason=END_STEP_BUDGET)
    stuck.turns = [t for t in stuck.turns if t.page_type != "carrying"]
    fine = a_trajectory("alfworld")

    traces = build_packet([fine, stuck], max_traces=2).traces
    # The episode that never picked anything up is the more instructive one.
    assert traces[0].end_reason == END_STEP_BUDGET


def test_the_packet_renders_for_either_benchmark():
    """`render_markdown` is what actually reaches the editor."""
    for benchmark in ("webshop", "alfworld"):
        text = build_packet([a_trajectory(benchmark) for _ in range(2)]).render_markdown()
        assert text.strip()
        foreign = "searches" if benchmark == "alfworld" else "navigations"
        assert foreign not in text


@pytest.mark.parametrize("benchmark", ["webshop", "alfworld"])
def test_summarise_and_format_work_for_either_benchmark(benchmark):
    trajectories = [a_trajectory(benchmark) for _ in range(2)]
    trajectories.append(a_trajectory(benchmark, reward=0.0, end_reason=END_STEP_BUDGET))
    report = summarise(trajectories, wall_seconds=10.0, label=benchmark)

    # `summarise` rounds to four places, which is the reported precision.
    assert report["score"]["success_rate"] == pytest.approx(2 / 3, abs=1e-4)
    assert report["score"]["purchase_rate"] == pytest.approx(2 / 3, abs=1e-4)
    flag = "reached_item_page_rate" if benchmark == "webshop" else "carried_something_rate"
    assert flag in report["effort"]
    # Rendering must not look up a key from the other benchmark.
    assert flag[:-5].replace("_", " ") in format_report(report)


def test_a_binary_reward_is_reported_as_such():
    binary = summarise([a_trajectory("alfworld")], wall_seconds=1.0)
    assert binary["score"]["binary_reward"] is True
    shaped = summarise([a_trajectory("webshop", reward=0.6)], wall_seconds=1.0)
    assert shaped["score"]["binary_reward"] is False


def test_a_webshop_batch_that_happens_to_score_only_zeros_is_still_shaped():
    """The reward's shape is the environment's, not the sample's.

    Inferring it from the batch gets the all-zero case backwards, and that is the
    case where it matters: a run in which nothing was bought is exactly when
    `purchase_rate` and `zero_reward_rate` are the numbers being looked for, and
    inference is what would drop them from the report.
    """
    zeros = [
        a_trajectory("webshop", reward=0.0, end_reason=END_STEP_BUDGET) for _ in range(3)
    ]
    report = summarise(zeros, wall_seconds=1.0)
    assert report["score"]["binary_reward"] is False
    assert "purchase rate" in format_report(report)


def test_the_console_score_block_does_not_restate_one_number_five_times():
    """Under a binary reward the other four score lines are the success rate again.

    They stay in the JSON, because a downstream reader keyed on `shaped_mean`
    should keep working for either benchmark. What they must not do is reach the
    console, where five numbers read as five findings.
    """
    binary = format_report(summarise([a_trajectory("alfworld")], wall_seconds=1.0))
    assert "success rate" in binary
    for line in ("shaped mean", "purchase rate", "shaped | purchased", "zero reward rate"):
        assert line not in binary, f"a binary-reward report still prints {line!r}"

    shaped = format_report(summarise([a_trajectory("webshop", reward=0.6)], wall_seconds=1.0))
    for line in ("shaped mean", "success rate", "purchase rate", "zero reward rate"):
        assert line in shaped, f"a shaped-reward report lost {line!r}"
    # And the shaped mean stays the headline, above the success rate, as it has
    # been in every report under `runs/`.
    assert shaped.index("shaped mean") < shaped.index("success rate")


def test_go_no_go_does_not_diagnose_partial_credit_that_cannot_exist():
    """On a binary reward, `shaped_mean` *is* the success rate.

    The two notes about partial credit would be restating the success rate in
    other words and calling it a second piece of evidence.
    """
    report = {"score": {"success_rate": 0.05, "shaped_mean": 0.05, "zero_reward_rate": 0.95}}
    shaped = go_no_go({"score": {**report["score"], "binary_reward": False}})
    binary = go_no_go({"score": {**report["score"], "binary_reward": True}})

    assert shaped["verdict"] == binary["verdict"] == "no-go"
    assert any("nearly \nbinary" in n or "nearly binary" in n for n in shaped["notes"])
    assert not any("nearly binary" in n for n in binary["notes"])
    # Reports written before the flag existed came from a shaped benchmark.
    assert go_no_go(report)["notes"] == shaped["notes"]


# -- the failure taxonomy ----------------------------------------------------


def test_webshop_failures_are_still_attributed_to_a_verifier_component():
    trajectory = a_trajectory("webshop", reward=0.75)
    trajectory.verifier_info["r_option"] = 0.0
    assert classify(trajectory) == FAILURE_MISSING_OPTION


def test_a_binary_benchmark_names_what_cut_the_episode_short():
    assert classify(a_trajectory("alfworld")) == SUCCESS
    truncated = a_trajectory("alfworld", reward=0.0, end_reason=END_STEP_BUDGET)
    assert classify(truncated) == f"{FAILURE_NO_PURCHASE}:{END_STEP_BUDGET}"


def test_a_terminal_episode_with_no_components_is_not_filed_as_a_webshop_failure():
    """An environment could end an episode and award nothing; say so plainly."""
    odd = a_trajectory("alfworld", reward=0.0)
    odd.verifier_info = {}
    assert classify(odd) == f"{FAILURE_INCOMPLETE}:{END_COMPLETED}"

"""The evidence packet, and the boundary it has to hold.

The packet is built from `Trajectory` objects that carry the verifier's own
numbers, so every trajectory here is loaded with unmistakable gold -- a reward
of 0.7777, an asin of B0SECRET99 -- and the tests assert none of it survives into
either the serialised packet or the text the editor is shown.
"""

from __future__ import annotations

import json

import pytest

from duet.phase_e.packet import (
    Aliaser,
    aggregate_packets,
    assert_packet_boundary,
    build_packet,
    select_trajectories,
)
from duet.rollout.trajectory import (
    END_PURCHASED,
    END_STEP_BUDGET,
    END_UNRECOGNISED,
    Trajectory,
    Turn,
)

GOLD_ASIN = "B0SECRET99"
GOLD_REWARD = 0.7777


def turn(index: int, action: str, *, recognised: bool = True, observation: str = "", blocked=False):
    return Turn(
        index=index,
        raw_response=action,
        action=action,
        action_type=action.split("[")[0],
        action_recognised=recognised,
        observation=observation,
        page_type="item_page" if "buy" in action or "B0" in action.upper() else "search_results",
        blocked=blocked,
        block_message="pick a variant first" if blocked else None,
        reward=0.0,
    )


def trajectory(
    goal_index: int,
    *,
    end_reason: str = END_PURCHASED,
    turns: list[Turn] | None = None,
    reward: float = GOLD_REWARD,
) -> Trajectory:
    turns = turns or [
        turn(0, "search[wireless speaker]", observation="Page 1 (Total results: 50)"),
        turn(1, f"click[{GOLD_ASIN.lower()}]", observation=f"{GOLD_ASIN} [SEP] Price: $12.0 [SEP] Buy Now"),
        turn(2, "click[buy now]", observation="Thank you for shopping with us!"),
    ]
    return Trajectory(
        goal_index=goal_index,
        instruction_text=f"i want a black speaker like {GOLD_ASIN}, price lower than 50.00 dollars",
        harness_name="h0",
        harness_fingerprint="abc123",
        turns=turns,
        reward=reward,
        success=reward >= 1.0,
        end_reason=end_reason,
        env_steps=len(turns),
        verifier_info={"asin": GOLD_ASIN, "r_type": 1.0, "r_option": 0.0, "r_price": 1.0},
        hook_stats={"fired": {"h0.strategy": 1}, "effects": {"h0.strategy": 1}, "overhead_ms": 0.4},
    )


def a_batch(n: int = 12) -> list[Trajectory]:
    reasons = [END_PURCHASED, END_STEP_BUDGET, END_UNRECOGNISED]
    return [
        trajectory(1500 + index, end_reason=reasons[index % len(reasons)])
        for index in range(n)
    ]


# -- the boundary ------------------------------------------------------------


def test_no_verifier_derived_field_reaches_the_serialised_packet():
    packet = build_packet(a_batch())
    assert_packet_boundary(packet.to_dict())


def test_neither_the_reward_nor_the_target_asin_appears_in_the_text():
    packet = build_packet(a_batch())
    blob = json.dumps(packet.to_dict()) + packet.render_markdown()
    assert GOLD_ASIN not in blob
    assert GOLD_ASIN.lower() not in blob
    assert "0.7777" not in blob
    assert "r_option" not in blob


def test_task_identity_is_withheld_so_a_hook_cannot_key_on_it():
    packet = build_packet(a_batch())
    blob = json.dumps(packet.to_dict())
    assert "goal_index" not in blob
    assert "1500" not in blob


def test_a_packet_built_only_from_successes_still_reveals_no_success():
    # Reward never enters selection, so a batch where everything scored 1.0 and
    # one where everything scored 0.0 produce identical packets.
    winners = [trajectory(1500 + i, reward=1.0) for i in range(6)]
    losers = [trajectory(1500 + i, reward=0.0) for i in range(6)]
    assert build_packet(winners).to_dict() == build_packet(losers).to_dict()


# -- product aliasing --------------------------------------------------------


def test_the_same_product_keeps_the_same_alias_across_a_packet():
    aliaser = Aliaser()
    first = aliaser.scrub("click[B01ABCDEFG] then B01ABCDEFG again")
    assert first.count("[PRODUCT_1]") == 2
    assert aliaser.scrub("B09ZZZZZZZ") == "[PRODUCT_2]"
    assert aliaser.distinct == 2


def test_aliasing_is_case_insensitive_because_clickables_are_lower_case():
    aliaser = Aliaser()
    assert aliaser.scrub("B01ABCDEFG") == aliaser.scrub("b01abcdefg")


def test_revisiting_one_product_stays_visible_after_aliasing():
    steps = [
        turn(0, "search[speaker]", observation="Page 1 (Total results: 50)"),
        turn(1, "click[b01abcdefg]", observation="B01ABCDEFG [SEP] Buy Now"),
        turn(2, "click[back to search]", observation="WebShop [SEP] Search"),
        turn(3, "click[b01abcdefg]", observation="B01ABCDEFG [SEP] Buy Now"),
    ]
    packet = build_packet([trajectory(1500, end_reason=END_STEP_BUDGET, turns=steps)])
    actions = [step.action for step in packet.traces[0].steps]
    assert actions.count("click[[PRODUCT_1]]") == 2
    # The instruction happens to name the gold product too, which is a second
    # distinct id and gets its own alias rather than colliding with the first.
    assert packet.distinct_products == 2
    assert "[PRODUCT_2]" in packet.traces[0].instruction


# -- selection and budgets ---------------------------------------------------


def test_selection_spreads_across_how_episodes_ended():
    packet = build_packet(a_batch(12), max_traces=3)
    assert len({trace.end_reason for trace in packet.traces}) == 3


def test_selection_is_deterministic():
    batch = a_batch(12)
    assert build_packet(batch).to_dict() == build_packet(batch).to_dict()


def test_a_trace_longer_than_the_step_budget_keeps_both_ends():
    steps = [turn(i, f"search[query {i}]", observation=f"obs {i}") for i in range(20)]
    packet = build_packet(
        [trajectory(1500, end_reason=END_STEP_BUDGET, turns=steps)], max_steps_per_trace=6
    )
    trace = packet.traces[0]
    assert len(trace.steps) == 6
    assert trace.omitted_steps == 14
    assert trace.steps[0].turn == 0
    assert trace.steps[-1].turn == 19


def test_the_token_budget_drops_traces_but_never_all_of_them():
    packet = build_packet(a_batch(12), max_traces=8, max_tokens=1)
    assert len(packet.traces) == 1


def test_a_long_observation_is_shortened_and_says_so():
    steps = [turn(0, "search[x]", observation="y" * 5000)]
    packet = build_packet([trajectory(1500, turns=steps)], max_obs_chars=100)
    observation = packet.traces[0].steps[0].observation
    assert len(observation) < 200
    assert "more characters" in observation


def test_an_empty_batch_is_refused():
    with pytest.raises(ValueError, match="empty batch"):
        build_packet([])


# -- content -----------------------------------------------------------------


def test_the_packet_reports_how_episodes_ended_and_what_hooks_did():
    packet = build_packet(a_batch(12))
    assert packet.scope["end_reasons"][END_STEP_BUDGET] == 4
    assert packet.scope["submitted_rate"] == pytest.approx(4 / 12, abs=5e-4)
    assert packet.harness_activity["fired"]["h0.strategy"] == 12


def test_an_ignored_action_is_marked_in_the_rendered_trace():
    steps = [
        turn(0, "search[speaker]", recognised=False, observation="Page 1 (Total results: 50)")
    ]
    packet = build_packet([trajectory(1500, end_reason=END_UNRECOGNISED, turns=steps)])
    assert "the store ignored this action" in packet.render_markdown()


def test_a_harness_block_is_visible_so_the_editor_can_judge_its_own_hooks():
    steps = [turn(0, "click[buy now]", blocked=True, observation="item page")]
    packet = build_packet([trajectory(1500, turns=steps)])
    assert "harness blocked it" in packet.render_markdown()


def test_selection_prefers_the_episode_that_never_opened_a_product():
    healthy = trajectory(1500, end_reason=END_STEP_BUDGET)
    stuck = trajectory(
        1501,
        end_reason=END_STEP_BUDGET,
        turns=[turn(i, f"search[x{i}]", recognised=False, observation="") for i in range(4)],
    )
    chosen = select_trajectories([healthy, stuck], limit=1)
    assert chosen[0].goal_index == 1501


# -- aggregation -------------------------------------------------------------


def test_aggregating_pools_counts_and_draws_traces_from_every_batch():
    packets = [build_packet(a_batch(6), batch_index=index, max_traces=2) for index in range(3)]
    pooled = aggregate_packets(packets, max_traces=4)
    assert pooled.episodes == 18
    assert pooled.scope["batches"] == 3
    assert len(pooled.traces) == 4
    assert_packet_boundary(pooled.to_dict())


def test_aggregating_nothing_is_refused():
    with pytest.raises(ValueError, match="empty set"):
        aggregate_packets([])

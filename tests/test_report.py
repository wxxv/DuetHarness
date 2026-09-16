"""Tests for the numbers that drive decisions.

The report is what says "go ahead with Phase-E" or "fix $h_0$ first", and what
sets the affordable scale of every later phase. A silently wrong aggregate here is
worse than a crash, so the aggregation, the failure attribution and the cost
arithmetic are each pinned down.
"""

from __future__ import annotations

import pytest

from duet.eval.heuristic import keywords, shopper_decision
from duet.eval.report import (
    FAILURE_MISSING_ATTRIBUTE,
    FAILURE_MISSING_OPTION,
    FAILURE_OVER_BUDGET,
    FAILURE_WRONG_PRODUCT,
    SUCCESS,
    TokenPrices,
    classify,
    format_report,
    go_no_go,
    scale_projection,
    summarise,
)
from duet.rollout.trajectory import (
    END_PURCHASED,
    END_STEP_BUDGET,
    Trajectory,
    Turn,
)


def make_trajectory(
    *,
    reward: float = 0.0,
    end_reason: str = END_PURCHASED,
    verifier_info: dict | None = None,
    turns: int = 3,
    page_types: tuple[str, ...] = ("search_results", "item_page", "done"),
    prompt_tokens: int = 100,
    completion_tokens: int = 10,
) -> Trajectory:
    trajectory = Trajectory(
        goal_index=0,
        instruction_text="i need a red mug",
        harness_name="h0",
        harness_fingerprint="abc123",
        reward=reward,
        success=reward >= 1.0,
        end_reason=end_reason,
        env_steps=turns,
        verifier_info=verifier_info or {},
        hook_stats={"effects": {"inject_guidance": 2}, "failures": {}, "overhead_ms": 1.5},
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
    )
    for index in range(turns):
        trajectory.turns.append(
            Turn(
                index=index,
                raw_response="click[buy now]",
                action="click[buy now]",
                action_type="click",
                action_recognised=True,
                page_type=page_types[index % len(page_types)],
            )
        )
    return trajectory


# -- failure attribution -----------------------------------------------------


def test_a_perfect_score_is_a_success():
    assert classify(make_trajectory(reward=1.0)) == SUCCESS


def test_an_unfinished_episode_names_why_it_stopped():
    """The end reason is kept in the bucket name.

    "Never bought anything" and "bought the wrong thing" call for completely
    different patches, and among the former, running out of steps and emitting
    garbage do too.
    """
    label = classify(make_trajectory(end_reason=END_STEP_BUDGET))
    assert label == f"no_purchase:{END_STEP_BUDGET}"


@pytest.mark.parametrize(
    "info,expected",
    [
        ({"r_type": 0.0, "r_att": 1.0, "r_option": 1.0, "r_price": 1.0}, FAILURE_WRONG_PRODUCT),
        ({"r_type": 1.0, "r_att": 1.0, "r_option": 1.0, "r_price": 0.0}, FAILURE_OVER_BUDGET),
        ({"r_type": 1.0, "r_att": 1.0, "r_option": 0.0, "r_price": 1.0}, FAILURE_MISSING_OPTION),
        ({"r_type": 1.0, "r_att": 0.5, "r_option": 1.0, "r_price": 1.0}, FAILURE_MISSING_ATTRIBUTE),
    ],
)
def test_each_verifier_component_gets_its_own_bucket(info, expected):
    assert classify(make_trajectory(reward=0.5, verifier_info=info)) == expected


def test_the_wrong_product_hides_its_own_downstream_failures():
    """Buying an unrelated product also fails options and attributes.

    Reporting those would blame the harness for not checking options when the real
    mistake was upstream in the search, and would point the editor at the wrong
    hook.
    """
    info = {"r_type": 0.0, "r_att": 0.0, "r_option": 0.0, "r_price": 0.0}
    assert classify(make_trajectory(reward=0.0, verifier_info=info)) == FAILURE_WRONG_PRODUCT


def test_partial_credit_with_no_failing_component_is_flagged_not_silently_dropped():
    trajectory = make_trajectory(reward=0.5, verifier_info={"r_type": 1.0})
    assert classify(trajectory) == "unattributed_partial_credit"


# -- aggregation -------------------------------------------------------------


def test_summarise_separates_shaped_score_from_success():
    """Both are needed: shaped is the sensitive signal, success is the headline."""
    batch = [
        make_trajectory(reward=1.0),
        make_trajectory(reward=0.5, verifier_info={"r_type": 1.0, "r_option": 0.0}),
        make_trajectory(reward=0.0, end_reason=END_STEP_BUDGET),
        make_trajectory(reward=0.0, verifier_info={"r_type": 0.0}),
    ]
    report = summarise(batch, wall_seconds=8.0)

    assert report["episodes"] == 4
    assert report["score"]["shaped_mean"] == pytest.approx(0.375)
    assert report["score"]["success_rate"] == pytest.approx(0.25)
    assert report["score"]["purchase_rate"] == pytest.approx(0.75)
    assert report["score"]["zero_reward_rate"] == pytest.approx(0.5)
    # Conditioning on a purchase separates "cannot finish" from "finishes badly".
    assert report["score"]["shaped_mean_given_purchase"] == pytest.approx(0.5)


def test_the_failure_distribution_covers_every_episode():
    batch = [
        make_trajectory(reward=1.0),
        make_trajectory(reward=0.5, verifier_info={"r_type": 1.0, "r_option": 0.0}),
        make_trajectory(reward=0.5, verifier_info={"r_type": 1.0, "r_option": 0.0}),
        make_trajectory(reward=0.0, end_reason=END_STEP_BUDGET),
    ]
    report = summarise(batch, wall_seconds=1.0)
    assert sum(report["failures"].values()) == len(batch)
    assert report["failures"][FAILURE_MISSING_OPTION] == 2


def test_an_empty_batch_reports_nothing_rather_than_dividing_by_zero():
    report = summarise([], wall_seconds=1.0)
    assert report["episodes"] == 0
    assert format_report(report) == "no episodes"


def test_hook_activity_is_summed_across_the_batch():
    report = summarise([make_trajectory(), make_trajectory()], wall_seconds=1.0)
    assert report["harness_activity"]["effects"] == {"inject_guidance": 4}
    assert report["harness_activity"]["overhead_ms_mean"] == pytest.approx(1.5)


# -- cost --------------------------------------------------------------------


def test_cached_prompt_tokens_are_billed_at_the_cheaper_rate():
    prices = TokenPrices(prompt_per_mtok=10.0, cached_prompt_per_mtok=1.0, completion_per_mtok=100.0)
    # 400k fresh at $10, 600k cached at $1, 1M completion at $100.
    cost = prices.cost(prompt=1_000_000, cached=600_000, completion=1_000_000)
    assert cost == pytest.approx(4.0 + 0.6 + 100.0)


def test_unknown_prices_report_zero_rather_than_guessing():
    assert TokenPrices().cost(prompt=10_000, cached=0, completion=10_000) == 0.0


def test_sampler_usage_beats_the_trajectory_sum():
    """The sampler counts real tokens; trajectories only see what was handed back.

    Blocked turns and reprompts make the two diverge, and the bill follows the
    sampler.
    """
    batch = [make_trajectory(prompt_tokens=100, completion_tokens=10)]
    report = summarise(
        batch,
        wall_seconds=1.0,
        usage={"prompt_tokens": 5000, "completion_tokens": 500, "cached_prompt_tokens": 4000, "requests": 7},
        prices=TokenPrices(prompt_per_mtok=1.0, cached_prompt_per_mtok=0.1, completion_per_mtok=2.0),
    )
    assert report["cost"]["prompt_tokens"] == 5000
    assert report["cost"]["sampler_requests"] == 7
    assert report["cost"]["cache_hit_rate"] == pytest.approx(0.8)
    assert report["cost"]["usd_total"] == pytest.approx((1000 * 1.0 + 4000 * 0.1 + 500 * 2.0) / 1e6, abs=1e-6)


def test_projection_scales_the_measured_per_episode_rate():
    batch = [make_trajectory() for _ in range(4)]
    report = summarise(
        batch,
        wall_seconds=40.0,
        usage={"prompt_tokens": 4_000_000, "completion_tokens": 0},
        prices=TokenPrices(prompt_per_mtok=1.0),
    )
    # 40s and $4 over 4 episodes, so 10s and $1 each.
    [row] = scale_projection(report, episodes=[1000])
    assert row["hours"] == pytest.approx(10 * 1000 / 3600, abs=0.01)
    assert row["usd"] == pytest.approx(1000.0, abs=0.01)


# -- go / no-go --------------------------------------------------------------


def _report_with(success: float, shaped: float, zero: float = 0.0) -> dict:
    return {"score": {"success_rate": success, "shaped_mean": shaped, "zero_reward_rate": zero}}


def test_a_mid_range_baseline_is_a_go():
    verdict = go_no_go(_report_with(0.3, 0.6))
    assert verdict["verdict"] == "go"


def test_a_floor_baseline_is_a_no_go():
    """Phase-E learns from the change a patch causes.

    With almost nothing succeeding, a patch cannot flip enough episodes for the
    gain to clear the noise, and the editor's within-group advantages vanish.
    """
    verdict = go_no_go(_report_with(0.02, 0.05, zero=0.95))
    assert verdict["verdict"] == "no-go"
    assert any("below" in note for note in verdict["notes"])
    assert any("score exactly zero" in note for note in verdict["notes"])


def test_a_ceiling_baseline_is_also_a_no_go():
    verdict = go_no_go(_report_with(0.9, 0.95))
    assert verdict["verdict"] == "no-go"
    assert any("above" in note for note in verdict["notes"])


def test_a_no_go_on_success_still_notes_a_usable_shaped_signal():
    """The softer read, which is the actionable one.

    A low success rate with a mid-range shaped score means partial credit still
    varies, so Phase-E may have a gradient even though the strict metric says no.
    """
    verdict = go_no_go(_report_with(0.05, 0.45))
    assert verdict["verdict"] == "no-go"
    assert any("mid-range" in note for note in verdict["notes"])


def test_the_verdict_bands_are_configurable():
    assert go_no_go(_report_with(0.05, 0.4), low=0.01)["verdict"] == "go"


# -- the non-LLM floor -------------------------------------------------------


def test_keywords_drops_the_price_clause():
    """WebShop's index has no price field, so those words only dilute the query."""
    query = keywords("i am looking for a red coffee mug, and price lower than 40.00 dollars")
    assert "dollars" not in query and "40" not in query
    assert "coffee" in query and "mug" in query and "red" in query


def test_keywords_never_returns_an_empty_query():
    # An empty search is rejected by the env, which would waste the whole episode.
    assert keywords("") == "product"
    assert keywords("i am looking for the and of") == "product"


def _prompt(*contents: str) -> list[dict]:
    """Alternating user/assistant turns, as the episode renders them."""
    messages: list[dict] = [{"role": "system", "content": "protocol"}]
    for index, content in enumerate(contents):
        messages.append({"role": "user" if index % 2 == 0 else "assistant", "content": content})
    return messages


def test_the_floor_searches_the_instruction_first():
    action = shopper_decision(
        _prompt("Customer instruction: i want a red coffee mug\n\nObservation:\nsearch bar")
    )
    assert action.startswith("search[")
    assert "coffee" in action


def test_the_floor_opens_a_product_then_buys_it():
    results = _prompt(
        "Customer instruction: i want a red coffee mug",
        "search[red coffee mug]",
        "Observation:\n[Back to Search] [Next >] B09ABCD123 Red Mug $9.99",
    )
    action = shopper_decision(results)
    # Page text carries ids uppercase; the env's clickable map is lowercased.
    assert action == "click[b09abcd123]"

    on_item = results + [
        {"role": "assistant", "content": action},
        {"role": "user", "content": "Observation:\n[Back to Search] size [small] [Buy Now]"},
    ]
    assert shopper_decision(on_item) == "click[buy now]"


def test_the_floor_does_not_reopen_a_product_it_already_saw():
    """Otherwise it loops between the result page and one item until the budget dies."""
    messages = _prompt(
        "Customer instruction: i want a mug",
        "search[mug]",
        "Observation:\nB09ABCD123 Mug A  B09ZZZZ999 Mug B",
        "click[b09abcd123]",
        "Observation:\nB09ABCD123 Mug A  B09ZZZZ999 Mug B",
    )
    assert shopper_decision(messages) == "click[b09zzzz999]"


def test_the_floor_pages_on_before_settling_for_a_seen_product():
    messages = _prompt(
        "Customer instruction: i want a mug",
        "search[mug]",
        "Observation:\nB09ABCD123 Mug A",
        "click[b09abcd123]",
        "Observation:\nB09ABCD123 Mug A",
    )
    assert shopper_decision(messages, page_limit=1) == "click[next >]"

    exhausted = messages + [
        {"role": "assistant", "content": "click[next >]"},
        {"role": "user", "content": "Observation:\nB09ABCD123 Mug A"},
    ]
    assert shopper_decision(exhausted, page_limit=1) == "click[b09abcd123]"


def test_the_floor_never_picks_product_options():
    """Deliberate: the verifier scores options, so the floor stays beatable.

    This is the headroom $h_0$ leaves for a patch, and the top WebShop failure
    mode. If the floor started choosing options, it would stop being a floor.
    """
    on_item = _prompt(
        "Customer instruction: i want a large red mug",
        "search[large red mug]",
        "Observation:\nB09ABCD123 Mug",
        "click[b09abcd123]",
        "Observation:\nsize [small] [large]\ncolor [red] [blue]\n[Buy Now]",
    )
    assert shopper_decision(on_item) == "click[buy now]"

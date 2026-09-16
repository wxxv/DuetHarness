"""Integration tests against a running WebShop env service.

Skipped unless a service answers on /health, because booting one costs 62s and
14GB. Start it with:

    python -m duet.scripts.serve_webshop --slots 32 --env-workers 2

These are the checks the fake environment cannot make: that the real WebShop
agrees with the wire contract, that concurrent episodes on the *same* goal do not
share a session, and that the real verifier scores through the whole episode
path.
"""

from __future__ import annotations

import asyncio

import httpx
import pytest

from duet.envs.webshop.client import WebShopClient
from duet.envs.webshop.tasks import load_split
from duet.harness.h0 import initial_harness
from duet.rollout.driver import run_batch, run_episode
from duet.rollout.sampler import CallbackSampler, ScriptedSampler


def _service_ready(url: str = "http://127.0.0.1:8731") -> bool:
    try:
        return bool(httpx.get(f"{url}/health", timeout=3.0).json().get("ready"))
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _service_ready(), reason="no WebShop env service on :8731")


@pytest.fixture
async def client():
    async with WebShopClient() as handle:
        yield handle


async def test_health_reports_the_full_catalogue(client):
    [health] = await client.health()
    assert health["ready"]
    assert health["num_goals"] == 12087
    assert health["num_products"] > 1_000_000


async def test_a_session_opens_on_the_requested_goal(client):
    task = load_split("dev")[0]
    handle = await client.open_session(task.goal_index)
    try:
        # The frozen split and the live environment must agree, or every reported
        # score is against a different task than the one recorded.
        assert handle.instruction_text == task.instruction_text
        assert handle.goal_index == task.goal_index
        assert handle.page.has_search_bar
        assert handle.page.page_type == "index"
    finally:
        await client.close_session(handle.session_id)


async def test_search_then_click_then_buy_scores(client):
    task = load_split("dev")[0]
    handle = await client.open_session(task.goal_index)
    try:
        results = await client.step(handle.session_id, "search[small end table easy assemble]")
        assert results.action_recognised
        assert results.page.page_type == "search_results"
        asins = [c for c in results.page.clickables if c.startswith("b0")]
        assert asins, "a search on the real index should return products"

        item = await client.step(handle.session_id, f"click[{asins[0]}]")
        assert item.page.page_type == "item_page"
        assert "buy now" in item.page.clickables

        done = await client.step(handle.session_id, "click[buy now]")
        assert done.done
        assert 0.0 <= done.reward <= 1.0
        # The verifier's breakdown arrives only at the end, and only here.
        assert set(done.verbose_info) >= {"r_type", "r_att", "r_option", "r_price"}
    finally:
        await client.close_session(handle.session_id)


async def test_an_unavailable_action_is_reported_as_unrecognised(client):
    task = load_split("dev")[0]
    handle = await client.open_session(task.goal_index)
    try:
        outcome = await client.step(handle.session_id, "click[definitely not a button]")
        assert not outcome.action_recognised
        assert outcome.reward == 0.0 and not outcome.done
    finally:
        await client.close_session(handle.session_id)


async def test_concurrent_sessions_on_the_same_goal_do_not_share_state(client):
    """Upstream keys sessions by str(goal_index); Phase-P needs K per task.

    Without a per-slot session prefix, K rollouts of one task would collide in
    `SimServer.user_sessions` and silently corrupt each other's page state.
    """
    task = load_split("dev")[0]
    handles = await asyncio.gather(*(client.open_session(task.goal_index) for _ in range(4)))
    try:
        assert len({h.session_id for h in handles}) == 4
        assert all(h.instruction_text == task.instruction_text for h in handles)

        # Drive them to different pages, then check nobody moved anybody else.
        await client.step(handles[0].session_id, "search[end table]")
        await client.step(handles[1].session_id, "search[coffee mug]")
        still_home = await client.step(handles[2].session_id, "click[definitely not a button]")
        assert still_home.page.page_type == "index"

        first = await client.step(handles[0].session_id, "click[next >]")
        assert first.page.page_type == "search_results"
        # Each session kept its own keywords rather than inheriting a neighbour's.
        second = await client.step(handles[1].session_id, "click[next >]")
        assert first.page.observation != second.page.observation
    finally:
        await asyncio.gather(*(client.close_session(h.session_id) for h in handles))


async def test_different_goals_get_different_instructions(client):
    tasks = load_split("dev")[:6]
    handles = await asyncio.gather(*(client.open_session(t.goal_index) for t in tasks))
    try:
        for task, handle in zip(tasks, handles, strict=True):
            assert handle.instruction_text == task.instruction_text
    finally:
        await asyncio.gather(*(client.close_session(h.session_id) for h in handles))


async def test_closing_twice_is_harmless(client):
    task = load_split("dev")[0]
    handle = await client.open_session(task.goal_index)
    await client.close_session(handle.session_id)
    await client.close_session(handle.session_id)


async def test_a_full_episode_runs_over_http(client):
    """The whole stack: harness hooks, HTTP env, real verifier."""
    task = load_split("dev")[0]

    def decide(messages):
        last = messages[-1]["content"]
        lowered = last.lower()
        if "buy now" in lowered:
            return "click[buy now]"
        # Product ids appear uppercase in the page text but the clickable map is
        # lowercased, which is exactly the kind of mismatch a real policy hits.
        for token in last.split():
            candidate = token.strip("[]().,").lower()
            if candidate.startswith("b0") and len(candidate) == 10:
                return f"click[{candidate}]"
        return "search[small end table easy assemble]"

    trajectory = await run_episode(task, initial_harness(), client, CallbackSampler(decide))
    assert trajectory.end_reason == "purchased"
    assert trajectory.env_steps >= 3
    assert trajectory.hook_stats["fired"]["on_episode_start"] == 1
    assert trajectory.wall_seconds > 0


async def test_a_concurrent_batch_completes(client):
    tasks = load_split("dev")[:12]
    trajectories = await run_batch(
        tasks,
        initial_harness(),
        client,
        ScriptedSampler(["search[table]", "click[buy now]"]),
        concurrency=12,
    )
    assert len(trajectories) == 12
    assert [t.goal_index for t in trajectories] == [t.goal_index for t in tasks]
    assert all(t.end_reason != "error" for t in trajectories), [
        t.error for t in trajectories if t.error
    ]

    [health] = await client.health()
    assert health["slots_free"] == health["num_slots"], "every lease must come back"

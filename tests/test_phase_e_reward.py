"""Paired batches and the reward they produce."""

from __future__ import annotations

import pytest

from duet.envs.webshop.tasks import TaskRef
from duet.harness.patch import Patch
from duet.phase_e.batches import (
    BatchIdentityError,
    PairedBatch,
    batch_identity,
    check_identity,
    make_paired_batches,
)
from duet.phase_e.reward import (
    BaselineCache,
    PatchScore,
    RolloutSettings,
    group_advantages,
    run_pair,
    score_patch,
    summarise_batch,
    task_transitions,
)
from duet.rollout.sampler import CallbackSampler
from tests.fake_env import FakeWebShopEnv

# The fake catalogue serves the same three products whatever the goal index, so a
# "batch" here varies only in task identity. That is enough to exercise pairing,
# identity checking and the reward arithmetic; what the products are is the real
# env's job to vary.
POOL = tuple(
    TaskRef(
        goal_index=index,
        instruction_text=(
            "i need a small end table that is easy to assemble; pick a blue-coated "
            "steel frame that won't rust, and price lower than 80.00 dollars"
        ),
        split="train_sft",
    )
    for index in range(1500, 1560)
)

def buys_without_selecting() -> CallbackSampler:
    """A policy that shops competently but never selects the required option.

    It decides from the page in front of it rather than from a step counter, so
    one instance can serve a whole batch concurrently -- a scripted list cannot,
    since its position would advance across episodes rather than within one.
    """

    def decide(messages: list[dict]) -> str:
        page = str(messages[-1].get("content", ""))
        if "Total results" in page:
            return "click[b09abcd001]"
        if "Buy Now" in page:
            return "click[buy now]"
        return "search[end table]"

    return CallbackSampler(decide)

#: Rewrites a premature Buy Now into selecting the option the instruction asks
#: for. It reads only the instruction text and the buttons on the page, both of
#: which the policy can see too.
SELECT_BEFORE_BUYING = """
def hook(ctx, nb):
    if "You have selected" in ctx["observation"]["text"]:
        return None
    wanted = ctx["task"]["instruction_text"].lower()
    for button in ctx["observation"]["clickables"]:
        if button in wanted:
            return {"kind": "normalize_action", "action": "click[" + button + "]"}
    return None
""".strip()


def select_patch(patch_id: str = "select") -> Patch:
    return Patch.from_dict(
        {
            "schema_version": "duet-patch-v1",
            "description": "select the required option before buying",
            "actions": [
                {
                    "type": "add_hook",
                    "hook": "on_before_commit",
                    "hook_id": "test.select",
                    "code": SELECT_BEFORE_BUYING,
                }
            ],
        },
        patch_id=patch_id,
    )


def settings_for(env: FakeWebShopEnv) -> RolloutSettings:
    return RolloutSettings(env=env, sampler=buys_without_selecting(), concurrency=4)


# -- batches -----------------------------------------------------------------


def test_pairs_are_disjoint_and_sized():
    batches = make_paired_batches(POOL, batch_size=4, count=3, seed=7)
    assert len(batches) == 3
    for batch in batches:
        assert batch.size == 4
        evidence = {task.goal_index for task in batch.evidence}
        transfer = {task.goal_index for task in batch.transfer}
        assert not evidence & transfer


def test_no_task_is_used_twice_across_batches():
    batches = make_paired_batches(POOL, batch_size=4, count=3, seed=7)
    seen = [
        task.goal_index for batch in batches for task in (*batch.evidence, *batch.transfer)
    ]
    assert len(seen) == len(set(seen))


def test_the_same_seed_reproduces_the_same_task_identities():
    first = make_paired_batches(POOL, batch_size=4, count=3, seed=7)
    again = make_paired_batches(POOL, batch_size=4, count=3, seed=7)
    other = make_paired_batches(POOL, batch_size=4, count=3, seed=8)
    assert [b.identity for b in first] == [b.identity for b in again]
    assert [b.identity for b in first] != [b.identity for b in other]


def test_a_pool_too_small_is_refused_rather_than_silently_shrunk():
    with pytest.raises(ValueError, match="need 40 tasks"):
        make_paired_batches(POOL[:20], batch_size=4, count=5)


def test_legs_at_different_offsets_never_share_a_task():
    # How the cold start covers a whole split. Each leg is its own process, so
    # the only thing keeping two of them off the same tasks is that they cut
    # different slices of one shuffle -- previously they shuffled separately
    # under different seeds and collided by luck.
    first = make_paired_batches(POOL, batch_size=4, count=2, seed=7, offset=0)
    second = make_paired_batches(POOL, batch_size=4, count=2, seed=7, offset=2)
    used = lambda bs: {t.goal_index for b in bs for t in (*b.evidence, *b.transfer)}
    assert not used(first) & used(second)


def test_offsetting_reads_the_batch_the_next_leg_would_have_run():
    # An offset names a batch in the shuffle, so a leg's slice is the same
    # whether it was cut by one invocation or by two.
    whole = make_paired_batches(POOL, batch_size=4, count=4, seed=7)
    tail = make_paired_batches(POOL, batch_size=4, count=2, seed=7, offset=2)
    assert [b.identity for b in tail] == [b.identity for b in whole[2:]]


def test_an_offset_batch_keeps_the_index_it_has_in_the_split():
    # The index lands in packets, reports and demonstration records. Restarting
    # it at zero per leg would make two different batches indistinguishable
    # once the legs are merged.
    batches = make_paired_batches(POOL, batch_size=4, count=2, seed=7, offset=3)
    assert [b.index for b in batches] == [3, 4]


def test_the_offsets_that_fit_cover_every_task_the_pool_can_pair():
    # The point of the exercise: consecutive legs consume the split rather than
    # resampling one slice of it.
    capacity = len(POOL) // (2 * 4)
    seen = {
        task.goal_index
        for offset in range(capacity)
        for batch in make_paired_batches(POOL, batch_size=4, count=1, seed=7, offset=offset)
        for task in (*batch.evidence, *batch.transfer)
    }
    assert len(seen) == capacity * 2 * 4


def test_a_leg_reaching_past_the_end_of_the_split_is_refused():
    with pytest.raises(ValueError, match="offset"):
        make_paired_batches(POOL, batch_size=4, count=3, seed=7, offset=5)


def test_a_task_is_evidence_or_transfer_but_never_both_across_legs():
    # The transfer half must stay unseen by the editor. That holds within one
    # leg by construction; across legs it holds only because every leg splits
    # the same shuffle at the same point.
    evidence, transfer = set(), set()
    for offset in range(len(POOL) // (2 * 4)):
        for batch in make_paired_batches(POOL, batch_size=4, count=1, seed=7, offset=offset):
            evidence |= {t.goal_index for t in batch.evidence}
            transfer |= {t.goal_index for t in batch.transfer}
    assert not evidence & transfer


def test_overlapping_halves_are_rejected_at_construction():
    with pytest.raises(ValueError, match="share tasks"):
        PairedBatch(index=0, evidence=POOL[:4], transfer=POOL[2:6])


def test_identity_is_order_sensitive():
    assert batch_identity(POOL[:4]) != batch_identity(tuple(reversed(POOL[:4])))


def test_a_rerun_that_lost_a_task_is_caught():
    with pytest.raises(BatchIdentityError, match="expected goal indices"):
        check_identity(POOL[:4], [1500, 1501, 1502], where="test")


# -- reward ------------------------------------------------------------------


async def test_a_patch_that_fixes_the_batch_earns_both_deltas():
    batch = make_paired_batches(POOL, batch_size=3, count=1, seed=1)[0]
    settings = settings_for(FakeWebShopEnv())
    cache = BaselineCache(settings)
    from duet.harness.h0 import initial_harness

    score = await score_patch(select_patch(), initial_harness(), batch, settings, baseline=cache)

    assert score.ok
    assert score.baseline is not None and score.baseline.evidence.j == 0.0
    assert score.patched is not None and score.patched.evidence.j == 1.0
    assert score.delta_evidence == pytest.approx(1.0)
    assert score.delta_transfer == pytest.approx(1.0)
    assert score.reward == pytest.approx(1.0)
    assert score.transitions == {"fixed": 3, "kept": 0, "regressed": 0, "still_failing": 0}


async def test_alpha_weights_the_two_halves():
    batch = make_paired_batches(POOL, batch_size=2, count=1, seed=1)[0]
    settings = settings_for(FakeWebShopEnv())
    from duet.harness.h0 import initial_harness

    base = initial_harness()
    for alpha in (0.0, 0.5, 1.0):
        score = await score_patch(
            select_patch(),
            base,
            batch,
            settings,
            baseline=BaselineCache(settings),
            alpha=alpha,
        )
        assert score.reward == pytest.approx(
            alpha * score.delta_evidence + (1 - alpha) * score.delta_transfer
        )


async def test_an_illegal_patch_scores_zero_without_running_an_episode():
    batch = make_paired_batches(POOL, batch_size=2, count=1, seed=1)[0]
    env = FakeWebShopEnv()
    settings = settings_for(env)
    from duet.harness.h0 import initial_harness

    illegal = Patch.from_dict(
        {
            "actions": [
                {"type": "add_hook", "hook": "on_before_commit", "code": "import os\ndef hook(ctx, nb):\n    return None"}
            ]
        }
    )
    score = await score_patch(illegal, initial_harness(), batch, settings, baseline=BaselineCache(settings))

    assert not score.ok
    assert score.reward == 0.0
    assert score.delta_evidence is None
    assert env.actions == []


async def test_a_patch_that_changes_nothing_is_refused_as_a_no_op():
    batch = make_paired_batches(POOL, batch_size=2, count=1, seed=1)[0]
    settings = settings_for(FakeWebShopEnv())
    from duet.harness.h0 import initial_harness

    inert = Patch.from_dict({"actions": [{"type": "set_param", "key": "max_steps", "value": 15}]})
    score = await score_patch(inert, initial_harness(), batch, settings, baseline=BaselineCache(settings))

    assert not score.ok
    assert "unchanged" in score.reason
    assert score.reward == 0.0


async def test_the_baseline_is_rerun_once_and_shared_across_patches():
    batch = make_paired_batches(POOL, batch_size=2, count=1, seed=1)[0]
    settings = settings_for(FakeWebShopEnv())
    from duet.harness.h0 import initial_harness

    base = initial_harness()
    cache = BaselineCache(settings)
    scores = [
        await score_patch(select_patch(f"p{index}"), base, batch, settings, baseline=cache)
        for index in range(3)
    ]

    assert cache.reruns == 1
    assert cache.hits == 2
    # Every patch was compared against the identical baseline numbers, which is
    # the property that lets a group ranking cancel the baseline's noise.
    assert len({tuple(score.baseline.evidence.rewards) for score in scores}) == 1


async def test_concurrent_scoring_still_reruns_the_baseline_only_once():
    import asyncio

    batch = make_paired_batches(POOL, batch_size=2, count=1, seed=1)[0]
    settings = settings_for(FakeWebShopEnv())
    from duet.harness.h0 import initial_harness

    base = initial_harness()
    cache = BaselineCache(settings)
    await asyncio.gather(
        *(
            score_patch(select_patch(f"p{index}"), base, batch, settings, baseline=cache)
            for index in range(4)
        )
    )
    assert cache.reruns == 1


async def test_run_pair_hands_back_the_trajectories_it_ran():
    batch = make_paired_batches(POOL, batch_size=2, count=1, seed=1)[0]
    settings = settings_for(FakeWebShopEnv())
    from duet.harness.h0 import initial_harness

    kept: dict[str, list] = {}
    outcome = await run_pair(
        batch, initial_harness(), settings, keep=lambda name, rows: kept.__setitem__(name, rows)
    )
    assert set(kept) == {"evidence", "transfer"}
    assert [t.goal_index for t in kept["evidence"]] == [t.goal_index for t in batch.evidence]
    assert outcome.evidence.goal_indices == tuple(t.goal_index for t in batch.evidence)


# -- bookkeeping -------------------------------------------------------------


def test_transitions_name_which_way_each_task_moved():
    baseline = summarise_batch(
        [_trajectory(reward) for reward in (0.0, 1.0, 1.0, 0.5)]
    )
    patched = summarise_batch([_trajectory(reward) for reward in (1.0, 1.0, 0.0, 0.5)])
    assert task_transitions(baseline, patched) == {
        "fixed": 1,
        "kept": 1,
        "regressed": 1,
        "still_failing": 1,
    }


def test_group_advantages_centre_and_scale_within_the_group():
    scores = [PatchScore(patch_id=str(i), ok=True, reward=r) for i, r in enumerate([0.0, 0.2, 0.4])]
    advantages = group_advantages(scores)
    assert sum(advantages) == pytest.approx(0.0)
    assert advantages[0] < advantages[1] < advantages[2]


def test_a_group_with_no_spread_yields_no_gradient():
    scores = [PatchScore(patch_id=str(i), ok=False, reward=0.0) for i in range(4)]
    assert group_advantages(scores) == [0.0, 0.0, 0.0, 0.0]


def _trajectory(reward: float):
    from duet.rollout.trajectory import END_PURCHASED, Trajectory

    return Trajectory(
        goal_index=0,
        instruction_text="",
        harness_name="h0",
        harness_fingerprint="f",
        reward=reward,
        success=reward >= 1.0,
        end_reason=END_PURCHASED,
    )

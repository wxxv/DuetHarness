"""Dividing a split between the legs of one cold-start collection.

The first collection gave every leg its own batch seed, so each leg shuffled
`train_sft` independently and took the front of its own shuffle. Eight legs of
that shape drew 1,401 of the split's 5,293 tasks and collided on 199 of them --
including 96 that were one leg's evidence and another's transfer, which is the
half the editor is never supposed to see.

Covering the split instead means one shuffle and consecutive slices of it, which
is what these cover: the plan is the thing that has to allocate offsets without
gaps or overlaps, because each leg runs in its own process and can only be told
where to start.
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from duet.phase_e.collect import (
    COLLECTION_SEED,
    PILOT_K,
    Leg,
    degraded_legs,
    merge,
    plan_covering,
    policy_url_for_index,
    run_leg,
    split_policy_base_urls,
    _policy_argv,
)

#: WebShop at the pilot's k, which is the collection that actually ran.
DEGRADED_LEGS = degraded_legs("webshop", PILOT_K)


def test_the_plan_uses_every_batch_the_split_can_pair():
    # The whole point: 26.5% of train_sft went into the first cold start
    # because the legs asked for 50 batches out of a possible 165.
    plan = plan_covering(165)
    assert sum(leg.packets for leg in plan) == 165


def test_legs_are_handed_consecutive_offsets():
    # Offsets belong to the whole plan, not to the legs one invocation runs.
    # `--only` resumes an interrupted collection by filtering this plan, so a
    # resumed leg reruns its own batches; assigning offsets over the subset
    # instead would drop it at 0, onto tasks another leg had already spent.
    plan = plan_covering(165)
    expected = 0
    for leg in plan:
        assert leg.offset == expected
        expected += leg.packets


def test_no_two_legs_claim_the_same_batch():
    spans = [range(leg.offset, leg.offset + leg.packets) for leg in plan_covering(165)]
    seen = [index for span in spans for index in span]
    assert len(seen) == len(set(seen))


def test_the_degraded_legs_keep_the_size_that_earned_their_coverage():
    # Their budget is set from the pilot's measured yield per packet, not from
    # the capacity, so a larger split buys more h0 and leaves this alone.
    plan = {leg.name: leg.packets for leg in plan_covering(165)}
    for name, _, packets, _ in DEGRADED_LEGS:
        assert plan[name] == packets


def test_h0_keeps_the_majority_of_the_budget():
    # Dividing the capacity evenly between the six harnesses would put h0 at
    # 15% of the demonstrations. h0 is the only leg whose variety grows with
    # its budget -- every packet brings sixteen unseen tasks failing in their
    # own way -- while a degraded leg repeats one repair against one injected
    # fault. Evenly split, the corpus would mostly teach undoing damage that
    # the harness Phase-E actually patches does not have.
    plan = plan_covering(165)
    h0 = sum(leg.packets for leg in plan if leg.harness == "h0")
    assert h0 / sum(leg.packets for leg in plan) >= 2 / 3


def test_the_degraded_budget_favours_the_legs_that_reach_delete_hook():
    # delete_hook is the action h0 never writes and Phase-E needs most: as the
    # loop runs, the harness accumulates hooks the editor itself added, and
    # some have to come back out. set_param is reachable too, but the pilot got
    # seven copies of one parameter change out of eight demonstrations, so
    # buying more of it buys mostly duplicates.
    budget = {name: packets for name, _, packets, _ in DEGRADED_LEGS}
    reaches_delete = budget["nagging"] + budget["bouncing"] + budget["both_hooks"]
    assert reaches_delete > sum(budget.values()) - reaches_delete


def test_the_extra_budget_goes_to_h0():
    # h0 is where the editor does the job Phase-E is training it for, so a
    # larger split buys more of that and none of the degraded coverage.
    h0 = lambda capacity: sum(
        leg.packets for leg in plan_covering(capacity) if leg.harness == "h0"
    )
    assert h0(165) - h0(60) == 105


def test_h0_is_split_into_legs_that_can_be_rerun_without_redoing_everything():
    # A leg is the unit of restart: it locks one output directory and one
    # process. One 125-batch leg would put nine hours behind a single failure.
    plan = plan_covering(165)
    h0 = [leg for leg in plan if leg.harness == "h0"]
    assert len(h0) > 1
    assert max(leg.packets for leg in h0) <= 40


def test_the_set_param_leg_still_asks_for_the_action_a_teacher_avoids():
    plan = {leg.name: leg for leg in plan_covering(165)}
    assert plan["starved_param"].actions == "set_param"


def test_a_split_too_small_for_the_degraded_legs_is_refused():
    with pytest.raises(ValueError, match="capacity"):
        plan_covering(sum(packets for _, _, packets, _ in DEGRADED_LEGS) - 1)


def test_leg_names_are_unique_because_each_one_is_an_output_directory():
    names = [leg.name for leg in plan_covering(165)]
    assert len(names) == len(set(names))


def test_a_leg_carries_the_offset_into_the_command_it_runs():
    leg = Leg("h0_00", "h0", 25, offset=14)
    assert leg.offset == 14 and leg.packets == 25


# -- the same plan on a second benchmark -------------------------------------


def test_webshops_plan_is_unchanged_by_being_expressed_in_proposals():
    # The leg budgets moved from packets to proposals so that a benchmark with a
    # third of the split can raise `k` instead of starving h0. WebShop ran at the
    # pilot's k, so its plan has to come back byte-identical -- these are the
    # numbers `runs/coldstart_full` was collected with.
    plan = {leg.name: (leg.packets, leg.offset) for leg in plan_covering(165)}
    assert plan == {
        "h0_00": (25, 0),
        "h0_01": (25, 25),
        "h0_02": (25, 50),
        "h0_03": (25, 75),
        "h0_04": (25, 100),
        "nagging": (12, 125),
        "bouncing": (10, 137),
        "both_hooks": (10, 147),
        "starved_param": (6, 157),
        "hurried": (2, 163),
    }


def test_raising_k_buys_the_same_degraded_yield_from_fewer_packets():
    """Which is the whole reason the budgets are counted in proposals.

    A degraded leg is bought for the demonstrations it yields, and a packet
    yields `k` of them. ALFWorld's `train_sft` pairs into 55 batches against
    WebShop's 165, so at a fixed packet budget the degraded legs would have
    taken 40 of the 55 and left the corpus mostly derived from harnesses broken
    on purpose -- which is not the harness Phase-E ever runs against.
    """
    at_pilot = degraded_legs("alfworld", PILOT_K)
    doubled = degraded_legs("alfworld", 2 * PILOT_K)
    assert sum(p for _, _, p, _ in at_pilot) == 40
    assert sum(p for _, _, p, _ in doubled) == 20
    for (_, _, slow, _), (_, _, fast, _) in zip(at_pilot, doubled):
        assert slow * PILOT_K == fast * 2 * PILOT_K


def test_a_leg_is_never_rounded_out_of_existence():
    # These legs are the only source of `delete_hook` and `set_param`. Rounding
    # the smallest one down to zero would remove an action from the corpus to
    # save one packet.
    for k in range(1, 40):
        legs = degraded_legs("alfworld", k)
        assert all(packets >= 1 for _, _, packets, _ in legs), k


def test_the_degraded_budget_is_absolute_and_h0_takes_whatever_is_left():
    """Which is what keeps a smaller split from changing the corpus's shape.

    The degraded legs buy a fixed number of demonstrations of two actions; that
    number came from the pilot and does not depend on how big the split is. So
    both benchmarks spend the same 120 proposals there, and the split's size
    shows up only in how much h0 gets on top -- 375 proposals on WebShop's 165
    batches, 210 on ALFWorld's 55. h0 keeps the clear majority either way, which
    is the property that matters: it is the only leg whose variety grows with
    its budget, since every packet brings sixteen unseen tasks failing in their
    own way, while a degraded leg repeats one repair against one injected fault.
    """
    for capacity, benchmark, k, expected_h0 in ((165, "webshop", 3, 375), (55, "alfworld", 6, 210)):
        plan = plan_covering(capacity, benchmark=benchmark, k=k)
        assert sum(leg.packets for leg in plan) == capacity
        by_h0 = sum(leg.packets for leg in plan if leg.harness == "h0") * k
        by_degraded = sum(leg.packets for leg in plan if leg.harness != "h0") * k
        assert by_degraded == 120, benchmark
        assert by_h0 == expected_h0, benchmark
        assert by_h0 > 1.5 * by_degraded, benchmark


def test_alfworld_swaps_the_leg_it_cannot_degrade_rather_than_dropping_it():
    """`starved` cannot truncate an ALFWorld observation -- see `degraded.starved`.

    The leg is replaced rather than deleted because its budget is not really
    for `starved`, it is for `set_param`: the one action a teacher will not
    reach for unless the harness it is shown has a number visibly set wrong.
    """
    names = {leg.name for leg in plan_covering(55, benchmark="alfworld", k=6)}
    assert "starved_param" not in names
    leg = next(leg for leg in plan_covering(55, benchmark="alfworld", k=6)
               if leg.actions == "set_param")
    assert leg.name == "amnesiac_param" and leg.harness == "degraded:amnesiac"


def test_dbbench_follows_alfworlds_leg_shape():
    """72 paired batches at k=6: degraded stays 20 packets, h0 keeps the rest."""
    plan = plan_covering(72, benchmark="dbbench", k=6)
    names = {leg.name for leg in plan}
    assert "amnesiac_param" in names
    assert "starved_param" not in names
    by_h0 = sum(leg.packets for leg in plan if leg.harness == "h0") * 6
    by_degraded = sum(leg.packets for leg in plan if leg.harness != "h0") * 6
    assert by_degraded == 120
    assert by_h0 > 1.5 * by_degraded


def test_an_unknown_benchmark_names_the_ones_that_have_legs():
    with pytest.raises(ValueError, match="no cold-start legs"):
        degraded_legs("atari", 3)


def _collect_args(**overrides):
    defaults = {
        "benchmark": "webshop",
        "k": 3,
        "editor_temperature": 0.5,
        "batch_size": 16,
        "concurrency": 16,
        "split": "train_sft",
    }
    return SimpleNamespace(**{**defaults, **overrides})


def _fake_probe(exit_code: int, seen: list[tuple[str, ...]] | None = None):
    """Stand in for the subprocess, so a leg's outcome can be dictated."""

    async def spawn(*command, stdout=None, stderr=None):
        if seen is not None:
            seen.append(command)

        class Process:
            async def wait(self) -> int:
                return exit_code

        return Process()

    return spawn


def _leg_dir(root, leg: Leg, *, demonstrations: int, report: bool):
    out_dir = leg.out_dir(root)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "sft_candidates.jsonl").write_text(
        "".join(
            json.dumps({"reward": 0.1, "response": '<patch>{"actions": [{"type": "add_hook"}]}</patch>'})
            + "\n"
            for _ in range(demonstrations)
        )
    )
    if report:
        (out_dir / "report.json").write_text("{}")
    return out_dir


async def test_a_leg_that_died_partway_is_named_rather_than_merged_away(tmp_path, monkeypatch):
    # The probe writes demonstrations as it goes, so a crashed leg leaves a
    # valid partial corpus -- which is exactly why its absence cannot be the
    # signal any more. Left unchecked the run looks finished and only the
    # demonstration count is short, with nothing saying which leg is missing.
    leg = Leg("h0_00", "h0", 25, 0)
    _leg_dir(tmp_path, leg, demonstrations=3, report=False)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", _fake_probe(1))

    result = await run_leg(leg, _collect_args(), tmp_path, asyncio.Semaphore(1))
    assert result["complete"] is False
    assert result["kept"] == 3


async def test_a_no_go_verdict_is_not_a_failed_leg(tmp_path, monkeypatch):
    # The probe exits non-zero on no-go, which is a judgement about the reward
    # signal rather than a failure to collect. `hurried` runs two packets and is
    # expected to reach one, so the exit code cannot stand in for completion.
    leg = Leg("hurried", "degraded:hurried", 2, 163)
    _leg_dir(tmp_path, leg, demonstrations=2, report=True)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", _fake_probe(1))

    result = await run_leg(leg, _collect_args(), tmp_path, asyncio.Semaphore(1))
    assert result["complete"] is True
    assert result["kept"] == 2


async def test_the_leg_command_carries_what_makes_the_plan_hold(tmp_path, monkeypatch):
    # A leg is a separate process, so everything that keeps the collection
    # coherent has to survive the command line: the shared seed and the leg's
    # offset are what make the slices consecutive rather than each leg taking
    # the front of its own shuffle, which is how the first collection put 96
    # tasks in one leg's evidence and another's transfer. `--benchmark` joins
    # them because a leg that defaulted to another benchmark would draw its
    # slice from a different split entirely.
    leg = Leg("starved_param", "degraded:starved", 6, 157, actions="set_param")
    _leg_dir(tmp_path, leg, demonstrations=0, report=True)
    seen: list[tuple[str, ...]] = []
    monkeypatch.setattr(asyncio, "create_subprocess_exec", _fake_probe(0, seen))

    await run_leg(leg, _collect_args(), tmp_path, asyncio.Semaphore(1))
    command = seen[0]
    for flag, value in (
        ("--benchmark", "webshop"),
        ("--batch-seed", str(COLLECTION_SEED)),
        ("--batch-offset", "157"),
        ("--packets", "6"),
        ("--harness", "degraded:starved"),
        ("--actions", "set_param"),
        ("--k", "3"),
        ("--editor-temperature", "0.5"),
    ):
        assert command[command.index(flag) + 1] == value


async def test_a_leg_runs_at_the_concurrency_the_collection_was_given(tmp_path, monkeypatch):
    # Not forwarding this is silent and expensive: the probe's own default is
    # 16, so a collection told to use more would still have run every leg at
    # 16, using a third of a two-replica service and taking twice the wall
    # clock. Nothing in the output would have said so -- the demonstrations are
    # identical either way, only slower.
    leg = Leg("h0_00", "h0", 25, 0)
    _leg_dir(tmp_path, leg, demonstrations=0, report=True)
    seen: list[tuple[str, ...]] = []
    monkeypatch.setattr(asyncio, "create_subprocess_exec", _fake_probe(0, seen))

    await run_leg(leg, _collect_args(concurrency=48), tmp_path, asyncio.Semaphore(1))
    command = seen[0]
    assert command[command.index("--concurrency") + 1] == "48"


def test_comma_separated_policy_urls_are_one_replica_each():
    # Four vLLM copies of the same φ0, one per GPU. The probe sampler dials a
    # single /v1 endpoint, so a comma list has to be split here rather than
    # forwarded raw -- otherwise every leg would fail to connect.
    raw = (
        "http://127.0.0.1:8100/v1, http://127.0.0.1:8101/v1,"
        "http://127.0.0.1:8102/v1,http://127.0.0.1:8103/v1"
    )
    urls = split_policy_base_urls(raw)
    assert urls == (
        "http://127.0.0.1:8100/v1",
        "http://127.0.0.1:8101/v1",
        "http://127.0.0.1:8102/v1",
        "http://127.0.0.1:8103/v1",
    )
    assert policy_url_for_index(raw, 0) == urls[0]
    assert policy_url_for_index(raw, 4) == urls[0]
    assert policy_url_for_index(raw, 5) == urls[1]


async def test_parallel_legs_are_pinned_to_distinct_policy_replicas(tmp_path, monkeypatch):
    # `--parallel` is otherwise four probe processes hammering GPU 3. Pinning
    # by replica index is what actually uses the empty cards.
    seen: list[tuple[str, ...]] = []
    monkeypatch.setattr(asyncio, "create_subprocess_exec", _fake_probe(0, seen))
    args = _collect_args(
        policy_backend="openai",
        policy_base_url="http://127.0.0.1:8100/v1,http://127.0.0.1:8101/v1",
    )
    for index, name in enumerate(("h0_00", "h0_01")):
        leg = Leg(name, "h0", 2, index * 2)
        _leg_dir(tmp_path, leg, demonstrations=0, report=True)
        await run_leg(leg, args, tmp_path, asyncio.Semaphore(1), replica_index=index)

    assert seen[0][seen[0].index("--policy-base-url") + 1] == "http://127.0.0.1:8100/v1"
    assert seen[1][seen[1].index("--policy-base-url") + 1] == "http://127.0.0.1:8101/v1"
    assert "," not in seen[0][seen[0].index("--policy-base-url") + 1]


def test_policy_argv_does_not_forward_a_comma_list():
    args = _collect_args(
        policy_backend="openai",
        policy_base_url="http://127.0.0.1:8100/v1,http://127.0.0.1:8101/v1",
    )
    argv = _policy_argv(args, replica_index=1)
    assert argv[argv.index("--policy-base-url") + 1] == "http://127.0.0.1:8101/v1"


def test_merging_keeps_what_an_unfinished_leg_already_paid_for(tmp_path):
    plan = (Leg("h0_00", "h0", 25, 0), Leg("h0_01", "h0", 25, 25))
    _leg_dir(tmp_path, plan[0], demonstrations=2, report=True)
    _leg_dir(tmp_path, plan[1], demonstrations=1, report=False)

    summary = merge(tmp_path, plan)
    assert summary["total"] == 3
    assert summary["per_leg"] == {"h0_00": 2, "h0_01": 1}

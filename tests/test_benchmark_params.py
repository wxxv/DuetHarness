"""Per-benchmark budgets, and the places they have to survive.

A budget belongs to the benchmark: an ALFWorld task sends the policy searching a
room and gets 50 steps, WebShop gets far fewer. That makes `max_steps` legal at
50 under one benchmark and out of range under the other, so the bound has to
travel with the harness -- through validation, through a patch, through a
round-trip to disk, and into the episode's clamp.

The first test here is the one that matters most: WebShop's numbers are pinned by
a finished main experiment and must not move.
"""

from __future__ import annotations

import pytest

from duet.harness.hooks import (
    BENCHMARK_PARAM_SPECS,
    HARD_MAX_STEPS,
    coerce_param,
    default_params,
    hard_max_steps,
    param_specs,
)
from duet.envs.registry import BENCHMARK_NAMES, get_benchmark
from duet.harness.patch import Patch, PatchError, apply_patch, validate_patch
from duet.harness.spec import HarnessSpec
from duet.phase_e.score import load_harness


def test_webshops_own_numbers_are_untouched():
    """The main experiment ran under these; a change here invalidates it."""
    assert param_specs("webshop")["max_steps"] == (int, 4, 30, 15)
    assert param_specs("webshop")["max_obs_chars"] == (int, 200, 8000, 2000)
    assert param_specs("webshop")["max_history_turns"] == (int, 1, 30, 30)
    assert hard_max_steps("webshop") == 30
    assert HARD_MAX_STEPS == 30
    assert default_params("webshop")["max_steps"] == 15


def test_an_unknown_benchmark_falls_back_rather_than_raising():
    """`param_specs` is reached from spec validation, where a raise is unhelpful."""
    assert param_specs("nothing_like_this") == param_specs("webshop")
    assert hard_max_steps("nothing_like_this") == HARD_MAX_STEPS


def test_alfworld_gets_the_longer_episode():
    assert param_specs("alfworld")["max_steps"] == (int, 4, 50, 50)
    assert hard_max_steps("alfworld") == 50
    assert default_params("alfworld")["max_steps"] == 50


def test_dbbench_matches_the_official_round_limit():
    assert param_specs("dbbench")["max_steps"] == (int, 4, 20, 20)
    assert hard_max_steps("dbbench") == 20
    assert default_params("dbbench")["max_history_turns"] == 20
    assert default_params("dbbench")["max_steps"] == 20


def test_alfworlds_observation_floor_clears_its_longest_rendering():
    """Measured worst case is 1,887 chars across all 112 floor plans."""
    _kind, low, _high, default = BENCHMARK_PARAM_SPECS["alfworld"]["max_obs_chars"]
    assert low > 1887
    assert default > 1887


def test_every_benchmark_tunes_the_same_parameter_names():
    """A benchmark-only parameter would fork the editor's action space."""
    for benchmark in BENCHMARK_PARAM_SPECS:
        assert set(param_specs(benchmark)) == set(param_specs("webshop"))


@pytest.mark.parametrize("benchmark", BENCHMARK_NAMES)
def test_no_benchmarks_h0_is_short_of_memory_by_default(benchmark):
    """`max_history_turns` must not change meaning when the step budget does.

    An episode drops history only once it has run for longer than the window, so
    a window at or above the benchmark's step ceiling means "keep everything",
    and one below it is a memory limit. WebShop's 30 is the first of those: its
    ceiling is 30, so no episode can reach the window even under an editor that
    raises `max_steps` to its maximum. Carrying that *number* rather than its
    *meaning* to a 50-step benchmark silently makes it the second, which is a
    milder `amnesiac` -- a degradation -- installed into $h_0$ by accident.
    """
    window = default_params(benchmark)["max_history_turns"]
    assert window >= hard_max_steps(benchmark), (
        f"{benchmark}'s h0 forgets after {window} turns but may run for "
        f"{hard_max_steps(benchmark)}"
    )


@pytest.mark.parametrize("benchmark", BENCHMARK_NAMES)
def test_every_benchmark_can_still_be_made_to_forget(benchmark):
    """`amnesiac` is one of the few sources of a `set_param` demonstration."""
    _kind, low, _high, _default = param_specs(benchmark)["max_history_turns"]
    assert low == 1


# -- the bound travels with the harness --------------------------------------


@pytest.mark.parametrize(
    ("benchmark", "steps", "accepted"),
    [
        ("webshop", 30, True),
        ("webshop", 50, False),
        ("alfworld", 50, True),
        ("alfworld", 51, False),
    ],
)
def test_the_same_value_is_legal_under_one_benchmark_and_not_the_other(
    benchmark, steps, accepted
):
    if accepted:
        assert coerce_param("max_steps", steps, benchmark=benchmark) == steps
    else:
        with pytest.raises(ValueError, match="within"):
            coerce_param("max_steps", steps, benchmark=benchmark)


def test_a_spec_is_validated_against_its_own_benchmark():
    params = default_params("alfworld")
    assert HarnessSpec(params=params, benchmark="alfworld").param("max_steps") == 50
    with pytest.raises(ValueError, match="within"):
        HarnessSpec(params=params, benchmark="webshop")


def test_a_patch_is_validated_against_the_bases_benchmark():
    alfworld = HarnessSpec(params=default_params("alfworld"), benchmark="alfworld")
    webshop = HarnessSpec(params=default_params("webshop"))
    patch = Patch.from_dict({"actions": [{"type": "set_param", "key": "max_steps", "value": 45}]})

    assert validate_patch(patch, alfworld).ok
    assert not validate_patch(patch, webshop).ok
    with pytest.raises(PatchError):
        apply_patch(patch, webshop)


def test_a_patch_carries_the_benchmark_forward():
    base = HarnessSpec(params=default_params("alfworld"), benchmark="alfworld")
    patched, _ = apply_patch(
        Patch.from_dict({"actions": [{"type": "set_param", "key": "max_steps", "value": 40}]}),
        base,
    )
    assert patched.benchmark == "alfworld"
    # Losing the field would reset the bound to WebShop's and reject this on the
    # next patch, so keep applying.
    again, _ = apply_patch(
        Patch.from_dict({"actions": [{"type": "set_param", "key": "max_steps", "value": 48}]}),
        patched,
    )
    assert again.param("max_steps") == 48


def test_a_harness_survives_a_round_trip_to_disk():
    spec = HarnessSpec(params=default_params("alfworld"), benchmark="alfworld", name="h0_alfworld")
    restored = HarnessSpec.from_json(spec.to_json())
    assert restored.benchmark == "alfworld"
    assert restored.param("max_steps") == 50
    assert restored.fingerprint() == spec.fingerprint()


def test_a_harness_file_written_before_benchmarks_existed_reads_as_webshop():
    payload = HarnessSpec(params=default_params("webshop")).to_dict()
    del payload["benchmark"]
    assert HarnessSpec.from_dict(payload).benchmark == "webshop"


def test_the_fingerprint_ignores_the_benchmark():
    """It is shown to the editor, so folding a field in would rewrite every prompt."""
    # Values inside both benchmarks' bounds, so the same params are valid on both.
    shared = default_params("webshop") | {"max_steps": 20, "max_obs_chars": 3000}
    assert (
        HarnessSpec(params=shared, benchmark="webshop").fingerprint()
        == HarnessSpec(params=shared, benchmark="alfworld").fingerprint()
    )


# -- resolving a harness from the command line -------------------------------


def test_the_h0_sentinel_resolves_to_the_requested_benchmarks_h0():
    """`--harness h0` names a harness without saying whose.

    Every entry point takes the sentinel and a `--benchmark`, and before these
    were joined up the sentinel always produced WebShop's $h_0$ -- which then
    failed in `Episode` against an ALFWorld environment, one layer too late to
    say what the user had actually got wrong.
    """
    assert load_harness("h0", "alfworld").param("max_steps") == 50
    assert load_harness("h0", "webshop").param("max_steps") == 15
    assert load_harness("empty", "alfworld").benchmark == "alfworld"
    # The default is WebShop, which is what every command written before ALFWorld
    # existed relies on.
    assert load_harness("h0").benchmark == "webshop"


def test_a_harness_file_is_refused_when_it_is_for_another_benchmark(tmp_path):
    """The mistake a second benchmark makes available: a copy-pasted run path.

    Nothing downstream would notice until the episode ran one benchmark's hooks
    against the other's action language, so this is refused where the message can
    still name the file.
    """
    path = tmp_path / "harness.json"
    path.write_text(load_harness("h0", "alfworld").to_json())

    assert load_harness(str(path), "alfworld").param("max_steps") == 50
    with pytest.raises(ValueError, match="is for benchmark 'alfworld'"):
        load_harness(str(path), "webshop")


def test_a_degraded_sentinel_resolves_to_the_requested_benchmarks_version():
    """`degraded:bouncing` is a description of damage, not one fixed harness.

    Both benchmarks have a bounce, and they are not the same object: WebShop
    taxes the first purchase at `on_before_commit`, ALFWorld the first placement
    at `on_before_action`, because the game has no committing action to
    intercept. Resolving the sentinel without a benchmark is how the cold-start
    collection would have run WebShop's hooks against ALFWorld episodes.
    """
    for benchmark, hook in (
        ("webshop", "on_before_commit"),
        ("alfworld", "on_before_action"),
        ("dbbench", "on_before_commit"),
    ):
        spec = load_harness("degraded:bouncing", benchmark)
        assert spec.benchmark == benchmark
        bounce = next(entry for entry in spec.hooks if entry.hook_id == "bad.bounce")
        assert bounce.hook == hook


def test_a_degradation_one_benchmark_cannot_express_is_refused_by_name():
    """`starved` truncates nothing in ALFWorld -- see `degraded.starved`."""
    assert load_harness("degraded:starved", "webshop").param("max_obs_chars") == 300
    with pytest.raises(ValueError, match="unknown degraded harness"):
        load_harness("degraded:starved", "alfworld")


# -- how large a round is ----------------------------------------------------


def test_webshops_round_is_the_one_the_finished_runs_were_measured_at():
    """`runs/duet_main` was produced by these four numbers."""
    shape = get_benchmark("webshop").round_shape
    assert (shape.batch_size, shape.packets, shape.bundle_size) == (16, 8, 4)
    assert shape.val_split == "dev"


def test_alfworld_keeps_webshops_batch_size_and_spends_packets_instead():
    """The point of the pair of numbers, stated as the thing that could regress.

    $|B|$ is the size a patch's reward is measured at, and ALFWorld's $\\sigma_w$
    is 0.4027, so 16 keeps the paired noise at 0.0712 -- level with the 0.0714
    the pilot puts a real patch effect at. Halving it to 8 would make the round
    just as cheap, but at 0.1007 the editor's group of $K$ proposals would be
    ordered mostly by which draw got lucky. The cost is taken out of `packets`,
    where it buys fewer proposals rather than worse ones.
    """
    shape = get_benchmark("alfworld").round_shape
    assert shape.batch_size == get_benchmark("webshop").round_shape.batch_size == 16
    assert shape.packets < get_benchmark("webshop").round_shape.packets


@pytest.mark.parametrize("name", ["webshop", "alfworld"])
def test_a_rounds_optimiser_steps_are_the_same_size_as_each_other(name):
    """A trailing short bundle is legal, but neither benchmark should need one.

    `bundles_of` deliberately keeps a short tail rather than dropping it, so an
    uneven split is a quiet inefficiency rather than a failure: the round's last
    editor step would average over fewer proposals than its first for no stated
    reason. Both shapes are chosen to divide evenly, and this is what notices if
    one stops doing so.
    """
    from duet.train.grpo import bundles_of

    shape = get_benchmark(name).round_shape
    sizes = {len(bundle) for bundle in bundles_of(range(shape.packets), shape.bundle_size)}
    assert sizes == {shape.bundle_size}


@pytest.mark.parametrize(
    "name,pool_size,rounds", [("webshop", 5294, 10), ("alfworld", 1777, 10)]
)
def test_a_run_never_has_to_reuse_a_block_of_tasks(name, pool_size, rounds):
    """$T$ rounds of disjoint blocks is what makes the rounds independent draws.

    This is the constraint that actually decided ALFWorld's `packets`: its RL
    pool is a third of WebShop's, so eight packets would have run out of fresh
    blocks at round 7 and started re-measuring tasks the editor had already been
    fitted on.
    """
    from duet.phase_e.batches import pool_capacity

    shape = get_benchmark(name).round_shape
    blocks = pool_capacity(pool_size, shape.batch_size) // shape.packets
    assert blocks >= rounds


def test_the_loop_fills_the_round_from_the_benchmark_and_records_what_it_used():
    """A report has to be readable without knowing which defaults were implicit."""
    from duet.train.loop import LoopConfig

    assert LoopConfig().to_dict()["packets"] == 8  # unnamed benchmark is WebShop
    recorded = LoopConfig(benchmark="alfworld").to_dict()
    assert (recorded["batch_size"], recorded["packets"], recorded["bundle_size"]) == (16, 4, 2)
    assert recorded["val_split"] == "valid"
    assert None not in recorded.values()


def test_an_explicit_flag_still_beats_the_benchmarks_round():
    """The shape is a default, not a lock -- an ablation has to be able to move it."""
    from duet.train.loop import LoopConfig

    config = LoopConfig(benchmark="alfworld", packets=8, bundle_size=4)
    assert (config.packets, config.bundle_size, config.batch_size) == (8, 4, 16)


def test_phase_e_is_told_the_bundle_size_and_phase_p_is_not():
    """They share `--batch-size` and `--packets`; `--bundle-size` they do not.

    Both phases have a flag by that name, but Phase-P's divides `units` -- 64
    task-harness draws that have nothing to do with how many packets the editor
    averages a step over. Forwarding this one to both would silently shrink
    Phase-P's optimiser step on ALFWorld from 4 units to 2.
    """
    from pathlib import Path

    from duet.train.loop import LoopConfig, LoopState, phase_e_argv, phase_p_argv

    config = LoopConfig(benchmark="alfworld", editor_state="theta0")
    state = LoopState(editor_state_path="tinker://theta", harness_path="h0")
    argv = phase_e_argv(config, state, offset=0, seed=1, out_dir=Path("/tmp/e"))
    assert argv[argv.index("--bundle-size") + 1] == "2"
    assert "--bundle-size" not in phase_p_argv(
        config, state, harness_path="h.json", offset=0, seed=1, out_dir=Path("/tmp/p")
    )

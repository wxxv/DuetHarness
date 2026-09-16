"""The bookkeeping around the two phases.

None of this costs a rollout, and all of it decides how a run that costs
thousands of them ends: which checkpoint gets tested, how long the trajectory
runs, and whether both phases of a round trained on the same tasks. Every failure
mode here is silent -- the loop finishes, writes a report, and selects the wrong
checkpoint.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from duet.train import phase_e as phase_e_module
from duet.train import phase_p as phase_p_module
from duet.train.loop import (
    STAGES_BY_VARIANT,
    Checkpoint,
    LoopConfig,
    LoopState,
    block_slice,
    build_parser,
    cache_key,
    conclude,
    extend_pool,
    measure,
    observe,
    phase_e_argv,
    phase_p_argv,
    settle_round,
    tally,
)


def a_checkpoint(n: int, *, round: int = 0, phase: str = "E", j_val: float | None = None, **kwargs):
    return Checkpoint(
        n=n,
        round=round,
        phase=phase,
        policy_model_path=kwargs.get("policy_model_path"),
        policy_state_path=kwargs.get("policy_state_path", ""),
        editor_model_path=kwargs.get("editor_model_path"),
        editor_state_path=kwargs.get("editor_state_path", "theta0"),
        harness_path=kwargs.get("harness_path", "h0"),
        harness_fingerprint=kwargs.get("harness_fingerprint", "f0"),
        j_val=j_val,
        success_rate=kwargs.get("success_rate"),
    )


# -- the pre-registered configuration ----------------------------------------


def test_the_defaults_are_the_pre_registered_configuration():
    # §4.1 fixes these before training starts. A default that drifts from them
    # changes what a run launched without overrides *is*, and its report would
    # still be labelled DuetHarness -- so the drift would reach the paper rather
    # than a stack trace.
    loop = LoopConfig()
    e = phase_e_module.build_parser().parse_args([])
    p = phase_p_module.build_parser().parse_args([])

    assert loop.variant == "full"
    assert (e.k, p.k) == (8, 8), "K=8"
    assert (e.batch_size, p.batch_size, loop.batch_size) == (16, 16, 16), "|B|=16"
    assert (loop.packets, e.packets, p.packets) == (8, 8, 8), "8 packets per round"
    assert 2 * loop.packets * loop.batch_size == 256, "|B_t|=256"
    assert e.alpha == 0.5, "alpha=0.5"
    assert (loop.rounds, loop.warmup, loop.patience) == (10, 4, 3), "T=10, t_min=4, L=3"
    assert (loop.val_split, loop.val_offset, loop.val_limit) == ("dev", 0, 200), "dev[0:200]"


def test_the_default_round_costs_what_section_4_1_budgeted():
    # §4.1's accounting: ~2,300 Phase-E episodes, ~500 Phase-P, 2x200 validation,
    # and ~32,000 for one method by one seed at T=10. If a default changes without
    # this budget being revisited, the run stops being the one that was costed.
    loop = LoopConfig()
    e = phase_e_module.build_parser().parse_args([])
    p = phase_p_module.build_parser().parse_args([])

    shared_baseline = 2 * e.packets * e.batch_size
    patched_reruns = e.packets * e.k * 2 * e.batch_size
    assert shared_baseline + patched_reruns == 2304
    assert p.units * p.k == 512
    assert 2304 + 512 + 2 * loop.val_limit == 3216, "one round"
    # Plus $C_0$'s own evaluation, which only the first round pays.
    assert loop.rounds * 3216 + loop.val_limit == 32_360


# -- the task block ----------------------------------------------------------


def test_each_round_takes_the_next_block_of_the_same_shuffle():
    for round_index in range(5):
        offset, seed = block_slice(round_index, packets=8, capacity=165, batch_seed=100)
        assert (offset, seed) == (round_index * 8, 100)


def test_a_used_up_pass_reshuffles_rather_than_reusing_tasks():
    # capacity 165 holds 20 whole blocks of 8, with 5 batches left over that no
    # block can use without straddling the reshuffle.
    assert block_slice(19, packets=8, capacity=165, batch_seed=100) == (152, 100)
    assert block_slice(20, packets=8, capacity=165, batch_seed=100) == (0, 101)
    assert block_slice(41, packets=8, capacity=165, batch_seed=100) == (8, 102)


def test_no_block_runs_past_the_pools_capacity():
    # A block that straddled the boundary would belong to neither pass, and
    # `make_paired_batches` would refuse it at the worst possible moment.
    for round_index in range(60):
        offset, _seed = block_slice(round_index, packets=8, capacity=165, batch_seed=0)
        assert offset + 8 <= 165


def test_a_block_larger_than_the_pool_is_refused():
    with pytest.raises(ValueError):
        block_slice(0, packets=200, capacity=165, batch_seed=0)


# -- selecting the checkpoint -------------------------------------------------


def test_only_a_strict_improvement_moves_the_best_point():
    state = LoopState()
    assert observe(state, a_checkpoint(0, j_val=0.45))
    assert (state.j_best, state.n_best) == (0.45, 0)
    # Equal is not better. Ties must keep the earlier checkpoint, or a long flat
    # stretch would keep resetting the staleness counter and never early-stop.
    assert not observe(state, a_checkpoint(1, j_val=0.45))
    assert state.n_best == 0
    assert observe(state, a_checkpoint(2, j_val=0.46))
    assert state.n_best == 2


def test_the_companion_metric_never_moves_the_best_point():
    # §2 names both success and the shaped score, but §3.2 selects on the shaped
    # score alone. A checkpoint that wins on success while losing on J is exactly
    # the case the round-1 trajectory produced, and it must not be selected.
    state = LoopState()
    observe(state, a_checkpoint(0, j_val=0.55, success_rate=0.19))
    assert not observe(state, a_checkpoint(1, j_val=0.45, success_rate=0.30))
    assert (state.j_best, state.n_best) == (0.55, 0)


def test_a_checkpoint_with_no_number_cannot_win():
    state = LoopState()
    observe(state, a_checkpoint(0, j_val=0.45))
    assert not observe(state, a_checkpoint(1, j_val=None))
    assert state.n_best == 0


# -- early stopping ----------------------------------------------------------


def drive(j0: float, rounds_j, *, rounds: int = 10, warmup: int = 4, patience: int = 3) -> LoopState:
    """Replay the loop's per-round bookkeeping over scripted validation numbers.

    Mirrors the order `run_loop` uses: capture $n^*_{\\mathrm{prev}}$, observe both
    checkpoints, then settle the round once.
    """
    config = LoopConfig(rounds=rounds, warmup=warmup, patience=patience, editor_state="theta0")
    state = LoopState()
    c0 = a_checkpoint(0, round=-1, phase="init", j_val=j0)
    state.checkpoints.append(c0)
    observe(state, c0)

    for step, (j_e, j_p) in enumerate(rounds_j):
        if state.round >= config.rounds or state.stop_reason is not None:
            break
        assert state.round == step
        state.n_best_at_round_start = state.n_best
        for phase, value in (("E", j_e), ("P", j_p)):
            state.n += 1
            checkpoint = a_checkpoint(state.n, round=state.round, phase=phase, j_val=value)
            state.checkpoints.append(checkpoint)
            observe(state, checkpoint)
        stop = settle_round(state, config)
        state.round += 1
        if stop:
            break
    return state


def test_an_improving_trajectory_runs_to_the_round_budget():
    state = drive(0.45, [(0.46 + i * 0.01, 0.47 + i * 0.01) for i in range(10)])
    assert state.stop_reason is None
    assert state.n_stale == 0
    assert state.round == 10


def test_the_warmup_holds_the_stop_back_past_the_patience():
    # Flat from the start. Patience alone would fire after round 2 (t_stop 3);
    # the warm-up is what keeps three noisy early blocks from ending the run.
    state = drive(0.45, [(0.40, 0.41)] * 10, warmup=4, patience=3)
    assert state.stop_reason == "early"
    assert state.t_stop == 4
    assert state.n_stale == 4


def test_a_round_is_stagnant_only_when_neither_of_its_checkpoints_improved():
    # The E checkpoint improves and the P checkpoint does not, every round.
    # Counting staleness per checkpoint instead of per round would score each of
    # these rounds as half-stagnant and stop the run despite a rising J*.
    state = drive(0.45, [(0.50 + i * 0.01, 0.40) for i in range(4)], warmup=1, patience=1)
    assert state.stop_reason is None
    assert state.n_stale == 0
    assert state.n_best == 7  # the E checkpoint of the fourth round


def test_one_improvement_resets_the_drought():
    # Two stagnant rounds, an improvement, then two more. Patience is 3 and the
    # counter must be consecutive, so this may not stop.
    state = drive(
        0.45,
        [(0.40, 0.41), (0.40, 0.41), (0.50, 0.41), (0.40, 0.41), (0.40, 0.41)],
        warmup=1,
        patience=3,
    )
    assert state.stop_reason is None
    assert state.n_stale == 2


def test_the_patience_fires_once_the_warmup_is_served():
    improving = [(0.46, 0.47), (0.48, 0.49), (0.50, 0.51)]
    state = drive(0.45, improving + [(0.40, 0.41)] * 6, warmup=2, patience=2)
    assert state.stop_reason == "early"
    # Improves through rounds 0-2, then stagnates in 3 and 4. The warm-up was
    # already served long before, so here it is the patience that decides.
    assert state.t_stop == 5
    assert state.n_stale == 2


def test_exhausting_the_round_budget_is_not_recorded_as_a_decision():
    # A run that reached T and was then resumed with a larger T must continue.
    # Writing "budget" into the state would make the old budget block the new one,
    # and the loop would exit having done nothing while reporting success.
    state = drive(0.45, [(0.46 + i * 0.01, 0.47 + i * 0.01) for i in range(2)], rounds=2)
    assert state.stop_reason is None
    assert state.t_stop is None
    assert conclude(state, LoopConfig(rounds=2, editor_state="theta0")) == (2, "budget")
    # The same state under a larger budget concludes against that budget instead.
    assert conclude(state, LoopConfig(rounds=5, editor_state="theta0")) == (5, "budget")


def test_an_early_stop_is_a_decision_and_survives_a_larger_budget():
    state = drive(0.45, [(0.40, 0.41)] * 6, warmup=2, patience=2)
    assert (state.stop_reason, state.t_stop) == ("early", 2)
    assert conclude(state, LoopConfig(rounds=99, editor_state="theta0")) == (2, "early")


# -- the harness history pool -------------------------------------------------


def test_the_pool_grows_by_value_and_a_round_that_installed_nothing_does_not_grow_it():
    state = LoopState()
    assert extend_pool(state, "h0", "f0")
    assert not extend_pool(state, "runs/round-00/phase_e/harness.json", "f0")
    assert len(state.pool) == 1
    assert extend_pool(state, "runs/round-01/phase_e/harness.json", "f1")
    assert [entry["fingerprint"] for entry in state.pool] == ["f0", "f1"]


# -- reusing a validation number ---------------------------------------------


async def test_a_pair_already_measured_is_not_measured_again(monkeypatch):
    # Step 17 says so, and it matters: a round whose generation budget refused
    # every candidate leaves the harness untouched, and re-measuring the same
    # (phi, h) pair would spend a thousand episodes to learn a known number.
    calls: list[tuple[str | None, str]] = []

    async def fake_evaluate(config, *, policy_model_path, spec, tasks, env, out_dir, label):
        calls.append((policy_model_path, spec.fingerprint()))
        return {
            "score": {"shaped_mean": 0.4524, "success_rate": 0.18},
            "cost": {"usd_total": 1.04, "episodes": 200},
            "wall_seconds": 258.0,
        }

    monkeypatch.setattr("duet.train.loop.evaluate", fake_evaluate)
    config = LoopConfig(editor_state="theta0")
    state = LoopState()

    first = await measure(
        config, state, a_checkpoint(1, harness_path="h0"), tasks=[], env=None, out_dir=Path("/tmp/a")
    )
    second = await measure(
        config, state, a_checkpoint(2, harness_path="h0"), tasks=[], env=None, out_dir=Path("/tmp/b")
    )

    assert len(calls) == 1
    assert first.j_val == second.j_val == pytest.approx(0.4524)
    assert not first.j_val_reused and second.j_val_reused
    # The companion metric rides along, or the reused row would read as a
    # checkpoint whose success was never measured.
    assert first.success_rate == second.success_rate == pytest.approx(0.18)
    # The reused number costs nothing, so it must not be billed twice.
    assert state.tally["usd"] == pytest.approx(1.04)
    assert state.tally["episodes"] == 200


async def test_a_changed_harness_is_measured_afresh(monkeypatch):
    calls: list[tuple[str | None, str]] = []

    async def fake_evaluate(config, *, policy_model_path, spec, tasks, env, out_dir, label):
        calls.append((policy_model_path, spec.fingerprint()))
        return {
            "score": {"shaped_mean": 0.5, "success_rate": 0.2},
            "cost": {"usd_total": 1.0, "episodes": 10},
        }

    monkeypatch.setattr("duet.train.loop.evaluate", fake_evaluate)
    state = LoopState()
    config = LoopConfig(editor_state="theta0")
    await measure(config, state, a_checkpoint(1, harness_path="h0"), tasks=[], env=None, out_dir=Path("/tmp/a"))
    await measure(config, state, a_checkpoint(2, harness_path="empty"), tasks=[], env=None, out_dir=Path("/tmp/b"))
    assert len(calls) == 2


def test_a_pair_is_identified_by_the_weights_it_samples_from():
    # Two checkpoint indices can name the same weights when a phase trained on
    # nothing, and that pair has already been measured.
    assert cache_key(None, "f0") == cache_key(None, "f0")
    assert cache_key("tinker://w1", "f0") != cache_key("tinker://w2", "f0")
    assert cache_key(None, "f0") != cache_key(None, "f1")


def test_the_tally_survives_a_report_with_no_cost_block():
    state = LoopState()
    tally(state, {"episodes": 12, "wall_seconds": 3.0})
    assert state.tally == {"usd": 0.0, "episodes": 12, "wall_seconds": 3.0}


# -- handing the phases their arguments --------------------------------------


def a_state() -> LoopState:
    return LoopState(
        editor_state_path="tinker://theta_t",
        policy_state_path="tinker://phi_t_state",
        policy_model_path="tinker://phi_t_weights",
        harness_path="h0",
        pool=[{"path": "h0", "fingerprint": "f0"}],
    )


def test_both_phases_of_a_round_are_handed_the_same_block():
    # §3.2 asks Phase-P to train on the same $\mathcal B_t$ Phase-E consumed. The
    # phases each derive the block from these flags, so agreeing here is what
    # makes them agree on the tasks.
    config = LoopConfig(editor_state="theta0", packets=8, batch_size=16, batch_seed=20260603)
    state = a_state()
    e = phase_e_module.build_parser().parse_args(
        phase_e_argv(config, state, offset=16, seed=20260604, out_dir=Path("/tmp/e"))
    )
    p = phase_p_module.build_parser().parse_args(
        phase_p_argv(config, state, harness_path="h1.json", offset=16, seed=20260604, out_dir=Path("/tmp/p"))
    )
    for name in ("split", "batch_size", "packets", "batch_seed", "batch_offset"):
        assert getattr(e, name) == getattr(p, name), name
    assert e.batch_offset == 16 and e.batch_seed == 20260604


def test_each_phase_resumes_from_its_own_side_and_samples_from_the_other():
    config = LoopConfig(editor_state="theta0")
    state = a_state()
    e = phase_e_module.build_parser().parse_args(
        phase_e_argv(config, state, offset=0, seed=1, out_dir=Path("/tmp/e"))
    )
    # Phase-E trains the editor, so it resumes theta and only *samples* phi.
    assert e.state == "tinker://theta_t"
    assert e.model_path == "tinker://phi_t_weights"

    p = phase_p_module.build_parser().parse_args(
        phase_p_argv(config, state, harness_path="h1.json", offset=0, seed=1, out_dir=Path("/tmp/p"))
    )
    # Phase-P trains the policy, so it resumes phi's *training state*, which is a
    # different address from the sampler weights above.
    assert p.state == "tinker://phi_t_state"
    assert p.harness == "h1.json"
    assert p.pool == "h0"


def test_an_uncold_started_policy_is_passed_as_base_weights_not_an_empty_path():
    # `--model-path ''` would be an address rather than an absence, and round 0
    # has no policy checkpoint to name.
    config = LoopConfig(editor_state="theta0")
    state = LoopState(editor_state_path="tinker://theta_0", harness_path="h0")
    args = phase_e_module.build_parser().parse_args(
        phase_e_argv(config, state, offset=0, seed=1, out_dir=Path("/tmp/e"))
    )
    assert args.model_path is None


def test_extra_flags_reach_the_phase_they_were_meant_for():
    config = LoopConfig(
        editor_state="theta0",
        phase_e_extra="--k 8 --gen-budget 16",
        phase_p_extra="--units 64 --rho 0.9",
    )
    state = a_state()
    e = phase_e_module.build_parser().parse_args(
        phase_e_argv(config, state, offset=0, seed=1, out_dir=Path("/tmp/e"))
    )
    p = phase_p_module.build_parser().parse_args(
        phase_p_argv(config, state, harness_path="h1.json", offset=0, seed=1, out_dir=Path("/tmp/p"))
    )
    assert e.k == 8 and e.gen_budget == 16
    assert p.units == 64 and p.rho == pytest.approx(0.9)


# -- resuming ----------------------------------------------------------------


def test_the_state_survives_a_round_trip_through_json():
    import json

    state = a_state()
    state.round = 3
    state.stage = "phase_p"
    state.n = 7
    state.j_best = 0.51
    state.n_best = 5
    # The one field a mid-round resume cannot recompute: it was captured before
    # Phase-E ran, and the checkpoints written since do not reveal it.
    state.n_best_at_round_start = 4
    state.n_stale = 2
    state.checkpoints = [a_checkpoint(n, j_val=0.4 + n / 100) for n in range(8)]
    state.j_cache = {cache_key(None, "f0"): 0.45}

    revived = LoopState.from_dict(json.loads(json.dumps(state.to_dict())))
    assert revived.to_dict() == state.to_dict()
    assert revived.n_best_at_round_start == 4
    assert revived.stage == "phase_p"
    assert [c.n for c in revived.checkpoints] == list(range(8))


def test_the_best_checkpoint_is_looked_up_by_index_not_by_position():
    state = LoopState()
    state.checkpoints = [a_checkpoint(n, j_val=0.4) for n in (0, 1, 2, 3)]
    state.n_best = 2
    best = state.best()
    assert best is not None and best.n == 2


def test_every_stage_name_the_loop_writes_is_one_it_can_resume_from():
    from duet.train.loop import STAGES

    assert STAGES == ("phase_e", "eval_e", "phase_p", "eval_p")
    assert LoopState().stage == STAGES[0]


# -- policy-only ablation ----------------------------------------------------


def test_policy_only_drops_the_editor_stages_and_starts_at_phase_p():
    # Appendix app:ablation: delete Phase-E, hold $h\equiv h_0$. The round still
    # has to be resumable, so the remaining stages keep the same names.
    config = LoopConfig(variant="policy_only")
    assert config.stages == ("phase_p", "eval_p")
    assert config.first_stage == "phase_p"
    assert not config.trains_editor
    assert STAGES_BY_VARIANT["full"][0] == "phase_e"


def test_policy_only_does_not_need_an_editor_checkpoint():
    # $\theta_0$ is unused. Requiring it would force a WebShop SFT address onto a
    # run that never samples the editor, and would block launching the ablation
    # from a machine that only has the policy stack.
    config = LoopConfig(variant="policy_only")
    assert config.editor_state == ""


def test_policy_only_still_trains_on_the_same_block_under_h0():
    # Same $\mathcal B_t$ as the full method, same Phase-P flags, current harness
    # and pool both $h_0$. The comparison is "what Phase-P does without a live
    # editor", not a different task stream.
    config = LoopConfig(variant="policy_only", packets=8, batch_size=16, batch_seed=20260603)
    state = LoopState(
        variant="policy_only",
        harness_path="h0",
        pool=[{"path": "h0", "fingerprint": "f0"}],
    )
    p = phase_p_module.build_parser().parse_args(
        phase_p_argv(config, state, harness_path="h0", offset=16, seed=20260604, out_dir=Path("/tmp/p"))
    )
    assert (p.split, p.batch_size, p.packets, p.batch_seed, p.batch_offset) == (
        "train_rl",
        16,
        8,
        20260604,
        16,
    )
    assert p.harness == "h0"
    assert p.pool == "h0"
    assert p.units == 64 and p.k == 8


def drive_policy_only(j0: float, rounds_j, *, rounds: int = 10, warmup: int = 4, patience: int = 3) -> LoopState:
    """One $J_{\\mathrm{val}}$ per round -- policy-only writes no E checkpoint."""
    config = LoopConfig(
        variant="policy_only", rounds=rounds, warmup=warmup, patience=patience
    )
    state = LoopState(variant="policy_only", stage=config.first_stage)
    c0 = a_checkpoint(0, round=-1, phase="init", j_val=j0)
    state.checkpoints.append(c0)
    observe(state, c0)

    for step, j_p in enumerate(rounds_j):
        if state.round >= config.rounds or state.stop_reason is not None:
            break
        assert state.round == step
        state.n_best_at_round_start = state.n_best
        state.n += 1
        checkpoint = a_checkpoint(state.n, round=state.round, phase="P", j_val=j_p)
        state.checkpoints.append(checkpoint)
        observe(state, checkpoint)
        stop = settle_round(state, config)
        state.round += 1
        if stop:
            break
    return state


def test_policy_only_early_stop_uses_one_checkpoint_per_round():
    # A flat trajectory of P-only numbers must still arm after warmup+patience,
    # or the ablation would run to $T$ for a reason the full method does not.
    state = drive_policy_only(0.45, [0.40] * 10, warmup=4, patience=3)
    assert state.stop_reason == "early"
    assert state.t_stop == 4
    assert state.n_stale == 4
    assert [c.phase for c in state.checkpoints] == ["init"] + ["P"] * 4


def test_an_unknown_variant_is_refused():
    with pytest.raises(ValueError, match="unknown variant"):
        LoopConfig(variant="harness_only")


def test_the_cli_exposes_policy_only_without_an_editor_state():
    args = build_parser().parse_args(["--variant", "policy_only", "--out", "runs/webshop_policy_only"])
    assert args.variant == "policy_only"
    assert args.editor_state == ""


# -- editor-only ablation ----------------------------------------------------


def test_editor_only_drops_the_policy_stages_and_starts_at_phase_e():
    config = LoopConfig(variant="editor_only", editor_state="theta0")
    assert config.stages == ("phase_e", "eval_e")
    assert config.first_stage == "phase_e"
    assert config.trains_editor and not config.trains_policy


def test_editor_only_still_hands_phase_e_the_same_block():
    config = LoopConfig(variant="editor_only", editor_state="theta0", packets=8, batch_size=16)
    state = LoopState(variant="editor_only", editor_state_path="tinker://theta_t", harness_path="h0")
    e = phase_e_module.build_parser().parse_args(
        phase_e_argv(config, state, offset=16, seed=20260604, out_dir=Path("/tmp/e"))
    )
    assert (e.split, e.batch_size, e.packets, e.batch_seed, e.batch_offset) == (
        "train_rl",
        16,
        8,
        20260604,
        16,
    )
    assert e.harness == "h0"
    assert e.state == "tinker://theta_t"
    assert e.model_path is None


def drive_editor_only(j0: float, rounds_j, *, rounds: int = 10, warmup: int = 4, patience: int = 3) -> LoopState:
    """One $J_{\\mathrm{val}}$ per round -- editor-only writes no P checkpoint."""
    config = LoopConfig(
        variant="editor_only",
        editor_state="theta0",
        rounds=rounds,
        warmup=warmup,
        patience=patience,
    )
    state = LoopState(variant="editor_only", stage=config.first_stage)
    c0 = a_checkpoint(0, round=-1, phase="init", j_val=j0)
    state.checkpoints.append(c0)
    observe(state, c0)

    for step, j_e in enumerate(rounds_j):
        if state.round >= config.rounds or state.stop_reason is not None:
            break
        assert state.round == step
        state.n_best_at_round_start = state.n_best
        state.n += 1
        checkpoint = a_checkpoint(state.n, round=state.round, phase="E", j_val=j_e)
        state.checkpoints.append(checkpoint)
        observe(state, checkpoint)
        stop = settle_round(state, config)
        state.round += 1
        if stop:
            break
    return state


def test_editor_only_early_stop_uses_one_checkpoint_per_round():
    state = drive_editor_only(0.45, [0.40] * 10, warmup=4, patience=3)
    assert state.stop_reason == "early"
    assert state.t_stop == 4
    assert [c.phase for c in state.checkpoints] == ["init"] + ["E"] * 4


def test_the_cli_exposes_editor_only():
    args = build_parser().parse_args(
        ["--variant", "editor_only", "--editor-state", "tinker://theta0", "--rounds", "4"]
    )
    assert args.variant == "editor_only"
    assert args.editor_state == "tinker://theta0"
    assert args.rounds == 4


# -- frozen editor -----------------------------------------------------------


def test_frozen_editor_keeps_both_phases_but_holds_theta():
    # Paper Appendix: same E→P alternation, every persistent patch from θ₀.
    config = LoopConfig(variant="frozen_editor", editor_state="theta0")
    assert config.stages == STAGES_BY_VARIANT["full"]
    assert config.trains_editor and config.trains_policy
    assert config.freezes_editor
    assert LoopConfig(variant="full", editor_state="theta0").freezes_editor is False


def test_frozen_editor_forwards_the_hold_to_phase_e():
    config = LoopConfig(variant="frozen_editor", editor_state="theta0")
    state = LoopState(variant="frozen_editor", editor_state_path="tinker://theta_0", harness_path="h0")
    e = phase_e_module.build_parser().parse_args(
        phase_e_argv(config, state, offset=0, seed=1, out_dir=Path("/tmp/e"))
    )
    assert e.freeze_editor is True
    assert e.state == "tinker://theta_0"
    full = phase_e_module.build_parser().parse_args(
        phase_e_argv(
            LoopConfig(editor_state="theta0"),
            LoopState(editor_state_path="tinker://theta_0", harness_path="h0"),
            offset=0,
            seed=1,
            out_dir=Path("/tmp/e2"),
        )
    )
    assert full.freeze_editor is False


def test_the_cli_exposes_frozen_editor():
    args = build_parser().parse_args(
        ["--variant", "frozen_editor", "--editor-state", "tinker://theta0", "--rounds", "4"]
    )
    assert args.variant == "frozen_editor"


def test_full_still_refuses_to_start_the_editor_from_base_weights():
    # Without this gate, `full` with a forgotten --editor-state starts θ from
    # unmodified base weights and never taught the editor a legal patch format.
    with pytest.raises(ValueError, match="cold-start SFT"):
        LoopConfig(variant="full").check_editor_state()


# -- w/o transfer batch ------------------------------------------------------


def test_no_transfer_keeps_both_phases_and_sets_alpha_to_one():
    # Paper Appendix: same E→P and θ₀ as `full`, r(P)=Δ_evidence only.
    config = LoopConfig(variant="no_transfer", editor_state="theta0")
    assert config.stages == STAGES_BY_VARIANT["full"]
    assert config.trains_editor and config.trains_policy
    assert config.editor_alpha == 1.0
    assert LoopConfig(variant="full", editor_state="theta0").editor_alpha is None
    config.check_editor_state()


def test_no_transfer_forwards_alpha_one_to_phase_e():
    config = LoopConfig(variant="no_transfer", editor_state="theta0")
    state = LoopState(variant="no_transfer", editor_state_path="tinker://theta_0", harness_path="h0")
    e = phase_e_module.build_parser().parse_args(
        phase_e_argv(config, state, offset=0, seed=1, out_dir=Path("/tmp/e"))
    )
    assert e.alpha == 1.0
    full = phase_e_module.build_parser().parse_args(
        phase_e_argv(
            LoopConfig(editor_state="theta0"),
            LoopState(editor_state_path="tinker://theta_0", harness_path="h0"),
            offset=0,
            seed=1,
            out_dir=Path("/tmp/e2"),
        )
    )
    assert full.alpha == 0.5


def test_no_transfer_alpha_wins_over_phase_e_extra():
    config = LoopConfig(
        variant="no_transfer", editor_state="theta0", phase_e_extra="--alpha 0.0"
    )
    e = phase_e_module.build_parser().parse_args(
        phase_e_argv(
            config,
            LoopState(editor_state_path="tinker://theta_0"),
            offset=0,
            seed=1,
            out_dir=Path("/tmp/e"),
        )
    )
    assert e.alpha == 1.0


def test_the_cli_exposes_no_transfer():
    args = build_parser().parse_args(
        [
            "--variant",
            "no_transfer",
            "--editor-state",
            "tinker://theta0",
            "--out",
            "runs/webshop_no_transfer",
        ]
    )
    assert args.variant == "no_transfer"
    assert args.editor_state == "tinker://theta0"


# -- w/o evidence batch ------------------------------------------------------


def test_no_evidence_keeps_both_phases_and_sets_alpha_to_zero():
    config = LoopConfig(variant="no_evidence", editor_state="theta0")
    assert config.stages == STAGES_BY_VARIANT["full"]
    assert config.trains_editor and config.trains_policy
    assert config.editor_alpha == 0.0
    config.check_editor_state()


def test_no_evidence_forwards_alpha_zero_to_phase_e():
    e = phase_e_module.build_parser().parse_args(
        phase_e_argv(
            LoopConfig(variant="no_evidence", editor_state="theta0"),
            LoopState(variant="no_evidence", editor_state_path="tinker://theta_0"),
            offset=0,
            seed=1,
            out_dir=Path("/tmp/e"),
        )
    )
    assert e.alpha == 0.0


def test_the_cli_exposes_no_evidence():
    args = build_parser().parse_args(
        [
            "--variant",
            "no_evidence",
            "--editor-state",
            "tinker://theta0",
            "--out",
            "runs/webshop_no_evidence",
        ]
    )
    assert args.variant == "no_evidence"

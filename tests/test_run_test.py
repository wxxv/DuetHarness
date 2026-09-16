"""The guards that keep the test split usable exactly once.

§3.4 and §4.1 make test a one-shot measurement on a checkpoint chosen by
validation alone. Nothing here checks arithmetic -- `summarise` is tested
elsewhere -- and everything here checks a way the protocol quietly stops holding:
a checkpoint picked by hand, decoding retyped, a stale report, a harness edited
after validation measured it, or a second run that leaves no trace.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pytest

from duet.eval.run_test import (
    ProtocolError,
    check_harness_held,
    policy_from_run,
    resolve_checkpoint,
    run_test,
    selection_block,
)
from duet.harness.h0 import empty_harness, initial_harness


def a_loop_report(**overrides) -> dict:
    report = {
        "config": {
            "base_model": "Qwen/Qwen3.5-9B",
            "renderer_name": "qwen3_5_disable_thinking",
            "temperature": 1.0,
            "max_tokens": 256,
            "max_context_tokens": 65216,
            "rounds": 10,
        },
        "t_stop": 7,
        "stop_reason": "early",
        "N": 14,
        "n_best": 9,
        "j_best": 0.5312,
        "best_checkpoint": {
            "n": 9,
            "round": 4,
            "phase": "P",
            "policy_model_path": "tinker://run/sampler_weights/phase-p-m3",
            "policy_state_path": "tinker://run/weights/phase-p-m3",
            "editor_state_path": "tinker://run/weights/phase-e-m3",
            "harness_path": "h0",
            "harness_fingerprint": initial_harness().fingerprint(),
            "j_val": 0.5312,
        },
        "trajectory": [
            {"n": n, "round": n // 2, "phase": "EP"[n % 2], "j_val": 0.45 + n / 200}
            for n in range(15)
        ],
        "pool": [{"path": "h0", "fingerprint": "f0"}, {"path": "h1.json", "fingerprint": "f1"}],
        "cost": {"usd": 812.5, "episodes": 41_000, "wall_seconds": 190_000.0},
    }
    report.update(overrides)
    return report


def a_run(tmp_path: Path, *, report: dict | None = None, state: dict | None = None) -> Path:
    run_dir = tmp_path / "duet_main"
    run_dir.mkdir(parents=True, exist_ok=True)
    payload = a_loop_report() if report is None else report
    (run_dir / "report.json").write_text(json.dumps(payload))
    if state is not None:
        (run_dir / "state.json").write_text(json.dumps(state))
    return run_dir


# -- which checkpoint gets tested ---------------------------------------------


def test_the_checkpoint_comes_from_the_runs_own_report(tmp_path):
    _report, checkpoint = resolve_checkpoint(a_run(tmp_path))
    assert checkpoint["n"] == 9
    assert checkpoint["policy_model_path"] == "tinker://run/sampler_weights/phase-p-m3"


def test_an_unfinished_run_has_no_n_star_to_test(tmp_path):
    run_dir = tmp_path / "duet_main"
    run_dir.mkdir()
    (run_dir / "state.json").write_text(json.dumps({"n": 6, "round": 3}))
    with pytest.raises(ProtocolError, match="does not exist"):
        resolve_checkpoint(run_dir)


def test_a_report_the_run_has_since_moved_past_is_refused(tmp_path):
    # The loop writes state after every stage and the report only when it returns.
    # State ahead of the report means rounds have happened since, so this report's
    # n* is the leader of a prefix rather than of the run.
    run_dir = a_run(tmp_path, state={"n": 20, "round": 10})
    with pytest.raises(ProtocolError, match="advanced past its report"):
        resolve_checkpoint(run_dir)


def test_a_report_matching_its_state_is_accepted(tmp_path):
    run_dir = a_run(tmp_path, state={"n": 14, "round": 7})
    _report, checkpoint = resolve_checkpoint(run_dir)
    assert checkpoint["n"] == 9


def test_a_checkpoint_validation_never_scored_cannot_be_the_one_it_chose(tmp_path):
    report = a_loop_report()
    report["best_checkpoint"]["j_val"] = None
    with pytest.raises(ProtocolError, match="never evaluated on validation"):
        resolve_checkpoint(a_run(tmp_path, report=report))


def test_a_run_naming_no_best_checkpoint_is_refused(tmp_path):
    with pytest.raises(ProtocolError, match="no best_checkpoint"):
        resolve_checkpoint(a_run(tmp_path, report=a_loop_report(best_checkpoint=None)))


# -- decoding must not drift from the rest of the table -----------------------


def test_decoding_is_inherited_from_the_run_not_defaulted():
    report = a_loop_report()
    report["config"]["temperature"] = 0.7
    report["config"]["max_tokens"] = 320
    policy = policy_from_run(report, report["best_checkpoint"])
    assert policy.temperature == pytest.approx(0.7)
    assert policy.max_tokens == 320
    assert policy.model_path == "tinker://run/sampler_weights/phase-p-m3"
    # §4.1 asks for identical decoding across methods, not a fixed sampling seed;
    # J_val and the Default baseline were both measured unseeded.
    assert policy.seed is None


def test_a_run_that_did_not_record_its_decoding_cannot_be_tested():
    report = a_loop_report()
    del report["config"]["temperature"]
    del report["config"]["renderer_name"]
    with pytest.raises(ProtocolError, match="temperature"):
        policy_from_run(report, report["best_checkpoint"])


def test_a_checkpoint_with_no_policy_path_tests_the_base_weights():
    # Round 0's Phase-E checkpoint has no policy checkpoint: phi_0 is the base
    # model, because the policy is not cold-started.
    report = a_loop_report()
    report["best_checkpoint"]["policy_model_path"] = None
    assert policy_from_run(report, report["best_checkpoint"]).model_path is None


# -- the harness must hold across every test task -----------------------------


@dataclass
class FakeTrajectory:
    harness_fingerprint: str


def test_one_harness_across_every_episode_is_what_passes():
    fingerprint = "60a5c2d79e0250a8"
    held = check_harness_held([FakeTrajectory(fingerprint)] * 500, fingerprint)
    assert held == fingerprint


def test_a_harness_that_changed_mid_test_is_caught_by_the_episodes():
    with pytest.raises(ProtocolError, match="changed during the test run"):
        check_harness_held(
            [FakeTrajectory("aaaa"), FakeTrajectory("aaaa"), FakeTrajectory("bbbb")], "aaaa"
        )


def test_episodes_run_under_a_harness_other_than_the_selected_one_are_caught():
    with pytest.raises(ProtocolError, match="but C_n\\* records"):
        check_harness_held([FakeTrajectory("aaaa")] * 3, "bbbb")


async def test_a_harness_edited_after_validation_measured_it_is_refused(tmp_path):
    # The checkpoint records the fingerprint validation scored. If the file it
    # points at no longer hashes to that, the number that won selection was
    # measured on something other than what would be tested.
    harness_file = tmp_path / "harness.json"
    harness_file.write_text(empty_harness().to_json())
    report = a_loop_report()
    report["best_checkpoint"]["harness_path"] = str(harness_file)
    report["best_checkpoint"]["harness_fingerprint"] = initial_harness().fingerprint()
    with pytest.raises(ProtocolError, match="has changed since validation"):
        await run_test(a_run(tmp_path, report=report))


# -- once, and visibly -------------------------------------------------------


async def test_a_run_that_has_already_been_tested_is_refused(tmp_path):
    run_dir = a_run(tmp_path)
    (run_dir / "test").mkdir()
    (run_dir / "test" / "report.json").write_text(
        json.dumps({"attempt": 1, "score": {"shaped_mean": 0.4812}})
    )
    with pytest.raises(ProtocolError, match="already exists"):
        await run_test(run_dir)


async def test_a_truncated_smoke_check_does_not_use_up_the_runs_one_test(tmp_path):
    # Checking the plumbing must not cost a real run its test. A truncated run is
    # kept out of `test/` entirely, so the one-shot guard neither fires for it nor
    # is satisfied by it.
    harness_file = tmp_path / "harness.json"
    harness_file.write_text(empty_harness().to_json())
    report = a_loop_report()
    report["best_checkpoint"]["harness_path"] = str(harness_file)
    report["best_checkpoint"]["harness_fingerprint"] = initial_harness().fingerprint()
    run_dir = a_run(tmp_path, report=report)
    (run_dir / "test").mkdir()
    (run_dir / "test" / "report.json").write_text(json.dumps({"attempt": 1}))

    # Already tested, so the full run is refused...
    with pytest.raises(ProtocolError, match="already exists"):
        await run_test(run_dir)
    # ...while a truncated one is not, because it is not that measurement.
    with pytest.raises(ProtocolError, match="has changed since validation"):
        await run_test(run_dir, limit=8)


async def test_forcing_a_second_test_gets_past_the_guard_and_is_numbered(tmp_path):
    # `--again` must not be silently ignored, and the refusal message must name the
    # attempt number that will be recorded.
    harness_file = tmp_path / "harness.json"
    harness_file.write_text(empty_harness().to_json())
    report = a_loop_report()
    report["best_checkpoint"]["harness_path"] = str(harness_file)
    report["best_checkpoint"]["harness_fingerprint"] = initial_harness().fingerprint()
    run_dir = a_run(tmp_path, report=report)
    (run_dir / "test").mkdir()
    (run_dir / "test" / "report.json").write_text(json.dumps({"attempt": 2}))

    with pytest.raises(ProtocolError, match="attempt 3"):
        await run_test(run_dir)
    # With --again it passes that guard and stops at the next one instead.
    with pytest.raises(ProtocolError, match="has changed since validation"):
        await run_test(run_dir, again=True)


# -- the main-table row ------------------------------------------------------


def test_the_row_carries_what_section_4_2_pre_registers():
    report = a_loop_report()
    block = selection_block(report, report["best_checkpoint"])
    assert block["n_star"] == 9 and block["N"] == 14
    assert block["t_stop"] == 7 and block["stop_reason"] == "early"
    assert block["j_val_at_n_star"] == pytest.approx(0.5312)
    # J_val(C_N) is the last checkpoint written, which is how §4.2 reads whether
    # the run regressed after its best point.
    assert block["j_val_at_N"] == pytest.approx(0.45 + 14 / 200)
    assert block["training_episodes"] == 41_000
    assert block["harness_pool_size"] == 2


def test_a_run_with_no_trajectory_still_produces_a_row():
    report = a_loop_report(trajectory=[])
    block = selection_block(report, report["best_checkpoint"])
    assert block["j_val_at_N"] is None
    assert block["n_star"] == 9

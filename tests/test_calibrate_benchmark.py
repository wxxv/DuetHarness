"""Calibration on a second benchmark, and the two ways it used to go wrong.

Calibration is what fixes $|B|$ for a whole experiment, so a number that came out
of the wrong environment does not announce itself -- it is plausible, it gets
written into a report, and the batch size derived from it is what every later
round pays for.

Both cases here are silent-wrong-answer cases rather than crashes: `--harness h0`
resolving to WebShop's $h_0$, and the WebShop `--reference` default surviving into
an ALFWorld run. Neither is caught by the pipeline running to completion.
"""

from __future__ import annotations

import argparse
import json

import pytest

from duet.harness.h0 import initial_harness
from duet.phase_e.calibrate import (
    _build_report,
    _load_reference_rewards,
    episode_shape,
    format_calibration,
)
from duet.rollout.trajectory import END_COMPLETED, END_PURCHASED, Trajectory, Turn


def a_row(benchmark: str | None, reward: float) -> str:
    """One line of a `trajectories.jsonl`, as an eval writes it."""
    trajectory = Trajectory(
        goal_index=1,
        instruction_text="x",
        harness_name="h0",
        harness_fingerprint="f",
        reward=reward,
        success=reward == 1.0,
        end_reason=END_COMPLETED if benchmark == "alfworld" else END_PURCHASED,
        env_steps=1,
        **({"benchmark": benchmark} if benchmark else {}),
    )
    payload = trajectory.to_dict()
    if benchmark is None:
        # A file written before `--benchmark` existed.
        del payload["benchmark"]
    return json.dumps(payload)


def args_for(benchmark: str, reference: str) -> argparse.Namespace:
    return argparse.Namespace(
        benchmark=benchmark,
        split="train_sft",
        offset=0,
        repeats=2,
        reference=reference,
        target_effect=0.05,
        probe_packets=8,
        probe_k=4,
        concurrency=16,
    )


def build(benchmark: str, reference: str) -> dict:
    return _build_report(
        label="test",
        spec=initial_harness(benchmark),
        matrix=[[1.0, 0.0], [1.0, 1.0]],
        args=args_for(benchmark, reference),
        episodes=4,
        mean_reward=0.75,
        seconds_per_episode=1.0,
        usd_per_episode=0.001,
        extra_cost={},
        policy={},
    )


def test_h0_is_the_calibrated_benchmarks_h0():
    """The step budget is the whole point: 50 for ALFWorld against WebShop's 15.

    Calibrating ALFWorld under a 15-step harness would measure a policy cut off
    mid-search, and the sigma_w that came out would be a fact about the wrong
    budget rather than about the environment.
    """
    assert initial_harness("alfworld").param("max_steps") == 50
    assert initial_harness("webshop").param("max_steps") == 15


def test_a_reference_file_from_another_benchmark_is_refused(tmp_path):
    reference = tmp_path / "trajectories.jsonl"
    reference.write_text("\n".join(a_row("webshop", r) for r in (0.6, 1.0, 0.0)) + "\n")

    with pytest.raises(SystemExit, match="but this is a 'alfworld' calibration"):
        build("alfworld", str(reference))

    # And the same file is exactly what a WebShop calibration wants.
    assert build("webshop", str(reference))["between_task"]["episodes"] == 3


def test_a_reference_written_before_benchmarks_existed_counts_as_webshop(tmp_path):
    """Which is what `runs/baseline_dev200/` is, and it is the shipped default."""
    reference = tmp_path / "trajectories.jsonl"
    reference.write_text("\n".join(a_row(None, r) for r in (0.6, 1.0)) + "\n")

    rewards, benchmarks = _load_reference_rewards(reference)
    assert rewards == [0.6, 1.0]
    assert benchmarks == {"webshop"}
    with pytest.raises(SystemExit):
        build("alfworld", str(reference))


def test_skipping_the_between_task_block_is_how_a_new_benchmark_calibrates(tmp_path):
    """Until that benchmark has a baseline eval of its own to bootstrap from."""
    report = build("alfworld", "")
    assert "between_task" not in report
    # The part that decides |B| does not depend on the reference at all.
    assert report["within_task"]["sigma"] >= 0.0
    assert report["recommendation"]["batch_size"] in (8, 16, 24, 32, 48, 64, 96)


def test_a_missing_reference_is_survivable_but_not_silent(tmp_path, capsys):
    report = build("alfworld", str(tmp_path / "nope.jsonl"))
    assert "between_task" not in report
    assert "no between-task reference" in capsys.readouterr().out


def test_the_report_records_which_benchmark_it_calibrated():
    """`--from` replays inherit it, and a report without it reads as WebShop."""
    assert build("alfworld", "")["within_task"]["benchmark"] == "alfworld"


# -- reading sigma_w in context ----------------------------------------------


def an_episode(benchmark: str, *, reward: float, end_reason: str, turns: int) -> Trajectory:
    return Trajectory(
        goal_index=1,
        benchmark=benchmark,
        instruction_text="x",
        harness_name="h0",
        harness_fingerprint="f",
        turns=[
            Turn(
                index=i,
                raw_response="go to desk 1",
                action="go to desk 1",
                action_type="go",
                action_recognised=i % 2 == 0,
                page_type="navigating",
            )
            for i in range(turns)
        ],
        reward=reward,
        success=reward == 1.0,
        end_reason=end_reason,
        env_steps=turns,
    )


def test_the_episode_shape_block_separates_a_noisy_env_from_a_broken_harness():
    """sigma_w cannot tell the two apart, and they call for opposite responses."""
    shape = episode_shape(
        [
            an_episode("alfworld", reward=1.0, end_reason=END_COMPLETED, turns=6),
            an_episode("alfworld", reward=0.0, end_reason="unrecognised_streak", turns=4),
        ]
    )
    assert shape["success_rate"] == 0.5
    assert shape["end_reasons"] == {END_COMPLETED: 1, "unrecognised_streak": 1}
    assert shape["turns_mean"] == 5.0
    # Half the actions above are unrecognised, which is the signal that would say
    # "fix the action language" rather than "widen the batch".
    assert shape["unrecognised_actions_mean"] == 2.5


def test_the_episode_shape_block_works_for_either_benchmark():
    """It reads `runtime_signals`, which is benchmark-specific under the hood."""
    for benchmark, end_reason in (("webshop", END_PURCHASED), ("alfworld", END_COMPLETED)):
        shape = episode_shape([an_episode(benchmark, reward=1.0, end_reason=end_reason, turns=3)])
        assert shape["success_rate"] == 1.0
        assert shape["end_reasons"] == {end_reason: 1}


def test_an_empty_batch_has_no_shape_rather_than_a_zero_one():
    """So `format_calibration` omits the block instead of printing zeroes."""
    assert episode_shape([]) == {}


def test_the_console_report_renders_with_and_without_the_shape_block():
    """Archived reports predate the block, and `--from` still has to print them."""
    report = build("alfworld", "")
    assert "how the episodes ran" not in format_calibration(report)

    report["episode_shape"] = episode_shape(
        [an_episode("alfworld", reward=1.0, end_reason=END_COMPLETED, turns=3)]
    )
    rendered = format_calibration(report)
    assert "how the episodes ran" in rendered
    assert f"ended `{END_COMPLETED}`" in rendered

"""Pins every WebShop-visible behaviour, so the ALFWorld refactor cannot move it.

Supporting a second benchmark means factoring benchmark-specific logic out of the
shared episode state machine, and the dangerous failure mode of that refactor is
a *silently* perturbed prompt: the episode would still buy the right product and
every behavioural assertion in the suite would still pass, while the policy now
reads a different context than the one the finished WebShop runs were measured
under. Ordinary tests assert properties and would miss it. This one freezes the
exact bytes -- rendered prompts, the actions that reach the environment, and the
resulting trajectories -- across the scenarios the harness exists to handle.

The scenarios deliberately include the failure paths, not just the happy one:
those are where hooks fire, and hook text is prompt text.

Regenerate only on purpose:

    DUET_REGENERATE_GOLDEN=1 python -m pytest tests/test_golden_webshop.py

A diff here is either a bug or an intended protocol change; an intended one has
to be recorded together with which runs under `runs/` it invalidates.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import pytest

from duet.config import WEBSHOP_SPLITS_DIR
from duet.envs.webshop.tasks import SPLIT_NAMES, TaskRef, load_gold_records, load_split
from duet.harness.h0 import empty_harness, initial_harness
from duet.rollout.driver import run_episode
from duet.rollout.sampler import ScriptedSampler
from tests.fake_env import FakeWebShopEnv

GOLDEN_DIR = Path(__file__).parent / "golden"
BEHAVIOUR_GOLDEN = GOLDEN_DIR / "webshop_behaviour.json"
SPLITS_GOLDEN = GOLDEN_DIR / "webshop_splits.json"
REGENERATE = os.environ.get("DUET_REGENERATE_GOLDEN") == "1"

#: Measured durations. Behaviour must be reproducible; wall-clock cannot be.
TIMING_KEYS = frozenset({"wall_seconds", "env_seconds", "sample_seconds", "overhead_ms"})

INSTRUCTION = (
    "i need a small end table that is easy to assemble; pick a blue-coated "
    "steel frame that won't rust, and price lower than 80.00 dollars"
)

#: Scripted action sequences, one per path through the episode state machine.
SCENARIOS = {
    "winning": ["search[small end table]", "click[b09abcd001]", "click[blue]", "click[buy now]"],
    "no_option": ["search[table]", "click[b09abcd001]", "click[buy now]"],
    "looping": ["search[table]", "click[b09abcd001]", "click[b09abcd001]", "click[b09abcd001]"],
    "unrecognised": ["click[nonexistent]"],
    "wrong_item": ["search[table]", "click[b09abcd003]", "click[clear]", "click[buy now]"],
    "budget": ["search[table]"],
}


def scrub(value: Any) -> Any:
    """Drop timing keys at every depth, leaving all text verbatim."""
    if isinstance(value, dict):
        return {key: scrub(item) for key, item in sorted(value.items()) if key not in TIMING_KEYS}
    if isinstance(value, (list, tuple)):
        return [scrub(item) for item in value]
    return value


def jsonable(value: Any) -> Any:
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return dataclasses.asdict(value)
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    return value


def canonical(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, ensure_ascii=False, indent=1)


def digest(payload: Any) -> str:
    return hashlib.sha256(canonical(jsonable(payload)).encode()).hexdigest()


async def behaviour_snapshot() -> dict[str, Any]:
    episodes: dict[str, Any] = {}
    for name, actions in sorted(SCENARIOS.items()):
        for harness_name, build in (("h0", initial_harness), ("h_empty", empty_harness)):
            env = FakeWebShopEnv()
            sampler = ScriptedSampler(actions)
            task = TaskRef(goal_index=500, instruction_text=INSTRUCTION, split="dev")
            trajectory = await run_episode(task, build(), env, sampler)
            episodes[f"{name}/{harness_name}"] = scrub(
                {
                    # The rendered prompts, verbatim -- the whole point of the file.
                    "prompts": [[dict(message) for message in call] for call in sampler.calls],
                    "actions_reaching_env": list(env.actions),
                    "sessions_closed": list(env.closed),
                    "trajectory": trajectory.to_dict(),
                }
            )
    return {
        "h0": initial_harness().to_dict(),
        "h_empty": empty_harness().to_dict(),
        "episodes": episodes,
    }


def splits_snapshot() -> dict[str, Any]:
    snapshot = {
        split: {"count": len(load_split(split)), "sha256": digest(load_split(split))}
        for split in SPLIT_NAMES
    }
    gold = load_gold_records("dev")
    snapshot["gold_dev"] = {"count": len(gold), "sha256": digest(gold)}
    return snapshot


async def test_webshop_behaviour_is_byte_identical_to_golden():
    snapshot = await behaviour_snapshot()

    # A golden test that pins an empty structure passes forever and guards
    # nothing, so the snapshot has to prove it captured something first.
    assert len(snapshot["episodes"]) == 2 * len(SCENARIOS)
    rendered = sum(
        len(str(message.get("content", "")))
        for episode in snapshot["episodes"].values()
        for call in episode["prompts"]
        for message in call
    )
    assert rendered > 50_000, f"only {rendered} chars of prompt captured; the snapshot is not exercising h0"

    if REGENERATE:
        GOLDEN_DIR.mkdir(exist_ok=True)
        BEHAVIOUR_GOLDEN.write_text(canonical(snapshot) + "\n")
        pytest.skip(f"regenerated {BEHAVIOUR_GOLDEN.name}")

    expected = json.loads(BEHAVIOUR_GOLDEN.read_text())
    assert snapshot["h0"] == expected["h0"], "h_0 itself changed"
    assert snapshot["h_empty"] == expected["h_empty"], "the empty harness changed"
    assert sorted(snapshot["episodes"]) == sorted(expected["episodes"])
    # Per scenario rather than whole-file: one failing assert on a 126KB dict
    # prints a diff nobody can read.
    for key in sorted(expected["episodes"]):
        assert snapshot["episodes"][key] == expected["episodes"][key], f"WebShop behaviour drifted in {key!r}"


@pytest.mark.skipif(
    not WEBSHOP_SPLITS_DIR.exists(),
    reason="frozen WebShop splits absent; data/ is gitignored, run scripts/prepare_webshop_data.py",
)
def test_frozen_webshop_splits_are_unchanged():
    snapshot = splits_snapshot()

    if REGENERATE:
        GOLDEN_DIR.mkdir(exist_ok=True)
        SPLITS_GOLDEN.write_text(canonical(snapshot) + "\n")
        pytest.skip(f"regenerated {SPLITS_GOLDEN.name}")

    expected = json.loads(SPLITS_GOLDEN.read_text())
    for split in sorted(expected):
        assert snapshot[split] == expected[split], f"the frozen {split!r} split moved"

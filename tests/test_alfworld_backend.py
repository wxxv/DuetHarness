"""The ALFWorld backend's decisions that need no TextWorld to check.

Importing the backend does not import TextWorld -- that happens inside
`_make_env` -- so the framing it strips off an observation, and the two invariants
its concurrency story rests on, are testable in the training env.

The live counterparts are in `tests/test_alfworld_service_live.py` and
`scripts/smoke_alfworld_service.py`.
"""

from __future__ import annotations

from duet.envs.alfworld.backend import GAME_STEP_CEILING, ALFWorldBackend
from duet.harness.hooks import hard_max_steps

TASK = "Your task is to: put a mug in coffeemachine."
RAW_FIRST = (
    "-= Welcome to TextWorld, ALFRED! =-\n"
    "\n"
    "You are in the middle of a room. Looking quickly around you, you see a "
    "cabinet 2, a cabinet 1, and a countertop 1.\n"
    "\n"
    f"{TASK}"
)


def first(text: str, task: str = TASK) -> str:
    return ALFWorldBackend._first_observation(text, task)


def test_the_opening_observation_keeps_only_the_room():
    """The banner says nothing and the episode renders the task itself."""
    cleaned = first(RAW_FIRST)
    assert cleaned.startswith("You are in the middle of a room")
    assert "Welcome to TextWorld" not in cleaned
    assert TASK not in cleaned
    assert "cabinet 2" in cleaned


def test_a_task_restated_with_different_spacing_is_still_removed():
    assert TASK not in first(f"{RAW_FIRST}  \n")


def test_an_opening_of_an_unexpected_shape_is_passed_through():
    """Better a redundant line than a room description lost to an assumption."""
    odd = "You are in the middle of a room. You see a bed 1."
    assert first(odd) == odd


def test_a_room_description_that_merely_mentions_the_task_is_kept():
    """Only a paragraph that *is* the task goes; one containing it stays."""
    text = (
        "-= Welcome to TextWorld, ALFRED! =-\n"
        "\n"
        f"You see a mug 1. {TASK} Good luck."
    )
    cleaned = first(text)
    assert cleaned.startswith("You see a mug 1")
    assert TASK in cleaned


def test_a_game_with_nothing_but_a_banner_keeps_its_text():
    """Stripping must never hand the policy an empty observation."""
    assert first("-= Welcome to TextWorld, ALFRED! =-").strip()


def test_the_games_step_ceiling_stays_clear_of_every_harness_budget():
    """`done` has to mean the game ended, not that it ran out of steps.

    If the editor could raise `max_steps` to the game's own ceiling, an episode
    that merely exhausted its budget would arrive as `done` with reward 0 and be
    recorded as a completed failure rather than a truncated one.
    """
    assert GAME_STEP_CEILING > hard_max_steps("alfworld") * 4


def test_env_workers_is_reported_as_one_and_is_not_a_parameter():
    """Concurrent TextWorld calls crash the process, so this cannot be tuned.

    See `runs/alfworld_concurrency.json`. The constructor deliberately takes no
    worker count, unlike WebShop's, where more workers were merely slower.
    """
    import inspect

    assert "max_env_workers" not in inspect.signature(ALFWorldBackend.__init__).parameters

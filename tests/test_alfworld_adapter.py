"""ALFWorld's action language, tested against shapes taken from live games.

The admissible sets below are verbatim from `train_rl` games at the three points
that matter -- room entry, standing at a receptacle with objects, and carrying
something -- so a change that breaks the real interface breaks these too.
"""

from __future__ import annotations

import pytest

from duet.envs.alfworld.adapter import (
    ACTION_PROTOCOL,
    HOOK_NAMES,
    ALFWorldAdapter,
    action_type,
    episode_phase,
    is_admissible,
    parse_action,
    render_observation,
)
from duet.envs.alfworld.types import Observation
from duet.harness.hooks import HOOK_ON_BEFORE_COMMIT
from duet.rollout.trajectory import END_COMPLETED

# Real sets, trimmed only in the number of `go to` entries.
ENTERED_ROOM = Observation(
    text="-= Welcome to TextWorld, ALFRED! =- You are in the middle of a room.",
    admissible=["go to bed 1", "go to desk 1", "go to sidetable 1", "help", "inventory", "look"],
)
AT_RECEPTACLE = Observation(
    text="On the sidetable 1, you see a alarmclock 1, a keychain 1, and a pencil 1.",
    admissible=[
        "examine sidetable 1",
        "go to desk 1",
        "help",
        "inventory",
        "look",
        "take alarmclock 1 from sidetable 1",
        "take keychain 1 from sidetable 1",
    ],
)
CARRYING = Observation(
    text="You pick up the alarmclock 1 from the sidetable 1.",
    admissible=[
        "examine sidetable 1",
        "go to desk 1",
        "help",
        "inventory",
        "look",
        "move alarmclock 1 to sidetable 1",
    ],
)

adapter = ALFWorldAdapter()


# -- parsing -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("go to cabinet 1", "go to cabinet 1"),
        ("move alarmclock 1 to desk 1", "move alarmclock 1 to desk 1"),
        # The forms a model actually wraps a command in.
        ("Action: take mug 1 from countertop 1", "take mug 1 from countertop 1"),
        ("action: look", "look"),
        ("> go to fridge 1", "go to fridge 1"),
        ("- open microwave 1", "open microwave 1"),
        ("1. go to shelf 2", "go to shelf 2"),
        ("```\nheat mug 1 with microwave 1\n```", "heat mug 1 with microwave 1"),
        ("`clean soapbar 1 with sinkbasin 1`", "clean soapbar 1 with sinkbasin 1"),
        ('"use desklamp 1"', "use desklamp 1"),
        ("I will go to drawer 3.", "go to drawer 3"),
        ("Go To Cabinet 4", "go to cabinet 4"),
        ("take   mug 1    from  countertop 1", "take mug 1 from countertop 1"),
        # Deliberating aloud ends on the decision, as on the WebShop side.
        (
            "Maybe go to desk 1, but first:\ntake pencil 1 from sidetable 1",
            "take pencil 1 from sidetable 1",
        ),
        ("", None),
        ("   \n  \n", None),
    ],
)
def test_parses_one_command_out_of_prose(raw, expected):
    assert parse_action(raw) == expected


def test_parsing_does_not_repair_an_inadmissible_command():
    """The failure mode the harness exists to fix has to survive parsing."""
    action = parse_action("go to cabinet 99")
    assert action == "go to cabinet 99"
    assert not is_admissible(action, ENTERED_ROOM)


def test_a_sentence_that_is_not_a_command_still_parses_to_something_inadmissible():
    """Better an inadmissible action a hook can see than a silent None."""
    action = parse_action("I am not sure what to do next")
    assert action is not None
    assert not is_admissible(action, ENTERED_ROOM)


@pytest.mark.parametrize(
    ("action", "expected"),
    [
        ("go to cabinet 1", "go"),
        ("take mug 1 from countertop 1", "take"),
        ("move mug 1 to shelf 1", "move"),
        ("heat mug 1 with microwave 1", "heat"),
        ("use desklamp 1", "use"),
        ("look", "look"),
        (None, None),
    ],
)
def test_action_type_is_the_verb(action, expected):
    assert action_type(action) == expected


# -- admissibility and rendering ---------------------------------------------


def test_admissibility_follows_the_games_own_list():
    assert is_admissible("take alarmclock 1 from sidetable 1", AT_RECEPTACLE)
    assert not is_admissible("take alarmclock 1 from sidetable 1", ENTERED_ROOM)
    assert not is_admissible("anything", None)


def test_the_policy_reads_the_admissible_list():
    rendered = render_observation(AT_RECEPTACLE)
    assert AT_RECEPTACLE.text in rendered
    for command in AT_RECEPTACLE.admissible:
        assert command in rendered


def test_rendering_survives_a_game_with_no_moves_left():
    bare = Observation(text="You put the mug on the shelf.", admissible=[])
    assert render_observation(bare) == bare.text


def test_a_tight_budget_costs_room_prose_and_never_the_commands():
    """The protocol tells the policy to choose from the list, so the list stays."""
    crowded = Observation(
        text="You are in the middle of a room. " + "You see a drawer. " * 200,
        admissible=AT_RECEPTACLE.admissible,
    )
    full = render_observation(crowded)
    assert len(full) > 2000

    fitted = render_observation(crowded, max_chars=1000)
    # The room prose is what got cut, and every command is still readable.
    assert len(fitted) < len(full) / 3
    assert fitted.count("You see a drawer.") < crowded.text.count("You see a drawer.")
    assert "truncated" in fitted
    for command in crowded.admissible:
        assert command in fitted


def test_a_budget_that_already_fits_changes_nothing():
    assert render_observation(AT_RECEPTACLE, max_chars=8000) == render_observation(AT_RECEPTACLE)


def test_the_adapter_fits_through_the_same_path():
    fitted = adapter.observation_text(AT_RECEPTACLE, max_chars=8000)
    assert fitted == render_observation(AT_RECEPTACLE)
    assert adapter.observation_text(None, max_chars=100) == ""


@pytest.mark.parametrize(
    ("observation", "expected"),
    [
        (ENTERED_ROOM, "navigating"),
        (AT_RECEPTACLE, "at_objects"),
        (CARRYING, "carrying"),
        (None, ""),
    ],
)
def test_phase_comes_from_the_verbs_on_offer(observation, expected):
    assert episode_phase(observation) == expected


def test_a_transform_verb_also_means_carrying():
    at_microwave = Observation(
        text="The microwave 1 is closed.",
        admissible=["heat mug 1 with microwave 1", "open microwave 1", "look"],
    )
    assert episode_phase(at_microwave) == "carrying"


# -- the adapter contract ----------------------------------------------------


def test_alfworld_has_four_lifecycle_points_not_five():
    assert len(HOOK_NAMES) == 4
    assert HOOK_ON_BEFORE_COMMIT not in adapter.hook_names


def test_nothing_commits_and_nothing_is_terminal_on_its_own():
    for action in ("move mug 1 to shelf 1", "use desklamp 1", "look"):
        assert not adapter.is_commit(action)
    assert not adapter.is_terminal(CARRYING)
    assert adapter.terminal_end_reason == END_COMPLETED


def test_success_is_binary():
    assert adapter.is_success(1.0)
    assert not adapter.is_success(0.0)
    assert not adapter.is_success(0.99)


def test_the_task_text_is_not_double_labelled():
    line = adapter.instruction_line("Your task is to: put some alarmclock on desk.")
    assert line == "Your task is to: put some alarmclock on desk."
    assert line.lower().count("task") == 1


def test_the_action_context_names_admissibility_as_harness_r1_does():
    ctx = adapter.action_context("take alarmclock 1 from sidetable 1", AT_RECEPTACLE)
    assert ctx["in_admissible"] is True
    assert ctx["type"] == "take"
    assert ctx["is_commit"] is False
    assert ctx["is_meta"] is False
    assert adapter.action_context("look", AT_RECEPTACLE)["is_meta"] is True


def test_the_protocol_documents_move_and_never_put():
    """`put ... in/on ...` is the literature's form; this game accepts `move`."""
    assert "move <object> to <place>" in ACTION_PROTOCOL
    assert "put <object>" not in ACTION_PROTOCOL


def test_the_protocol_states_the_one_object_limit():
    assert "carry only one" in ACTION_PROTOCOL

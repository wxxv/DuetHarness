"""The editor's prompt and evidence packet, on the ALFWorld side.

WebShop's rendering is pinned byte-for-byte in `test_golden_editor_prompt.py`.
What is left to check is the other half of that seam: that ALFWorld gets its own
prose rather than WebShop's with the nouns swapped, and that the two places the
packet formats an environment-specific line pick the ALFWorld wording.

The vocabulary test is the one that earns its keep. Every field moved onto
`EditorProfile` was WebShop prose before, and the failure mode of a partial move
is not an exception -- it is an ALFWorld editor being told about a store it will
never see, which reads as plausible and costs a whole round to notice.
"""

from __future__ import annotations

import pytest

from duet.harness.h0 import initial_harness
from duet.phase_e.editor_profile import editor_profile
from duet.phase_e.packet import build_packet, render_packet
from duet.phase_e.prompt import build_messages, system_prompt
from duet.rollout.trajectory import END_COMPLETED, END_STEP_BUDGET, Trajectory, Turn

#: Words that only make sense in a shop. `search` and `click` are deliberately
#: absent from this list: ALFWorld's own prose says the robot searches places,
#: and `search[query]` -- the form that would give WebShop away -- is caught by
#: its brackets below.
WEBSHOP_ONLY = (
    "store",
    "purchase",
    "product",
    "asin",
    "buy now",
    "add to cart",
    "shopping",
    "price ceiling",
    "search[",
    "click[",
    "[SEP]",
    "webshop",
)

COMMANDS = "; ".join(f"go to drawer {i}" for i in range(1, 20)) + "; inventory; look; help"


def a_trajectory(*, won: bool) -> Trajectory:
    turns = [
        Turn(
            index=0,
            raw_response="go to desk 1",
            action="go to desk 1",
            action_type="go",
            action_recognised=True,
            page_type="navigating",
            observation=(
                "You arrive at desk 1. On the desk 1, you see a alarmclock 1 and a mug 3."
                f"\n\nAvailable commands: {COMMANDS}"
            ),
        ),
        Turn(
            index=1,
            raw_response="take alarmclock 1 from desk 1",
            action="take alarmclock 1 from desk 1",
            action_type="take",
            action_recognised=True,
            page_type="carrying",
            observation=f"You pick up the alarmclock 1.\n\nAvailable commands: {COMMANDS}",
        ),
        Turn(
            index=2,
            raw_response="move alarmclock 1 to desk 1" if won else "put alarmclock 1 in desk 1",
            action="move alarmclock 1 to desk 1" if won else "put alarmclock 1 in desk 1",
            action_type="move" if won else None,
            action_recognised=won,
            page_type="carrying",
            done=won,
            observation="You move the alarmclock 1 to the desk 1." if won else "Nothing happens.",
        ),
    ]
    return Trajectory(
        goal_index=3,
        benchmark="alfworld",
        instruction_text="put some alarmclock on desk.",
        harness_name="h0",
        harness_fingerprint="deadbeef",
        turns=turns,
        reward=1.0 if won else 0.0,
        success=won,
        end_reason=END_COMPLETED if won else END_STEP_BUDGET,
        env_steps=len(turns),
    )


@pytest.fixture
def messages() -> list[dict[str, str]]:
    packet = build_packet([a_trajectory(won=True), a_trajectory(won=False)])
    return build_messages(packet, initial_harness("alfworld"))


def test_the_alfworld_prompt_has_substance_and_names_alfworlds_own_actions(messages):
    system = messages[0]["content"]
    assert len(system) > 6000, "the ALFWorld system prompt lost a section"
    # The command language, which is the one thing a WebShop-shaped prompt could
    # not have produced by accident.
    for command in ("take <object> from <place>", "move <object> to <place>", "go to <place>"):
        assert command in system
    assert "admissible" in system
    assert "on_before_commit" not in system, "ALFWorld has no committing hook point"


@pytest.mark.parametrize("word", WEBSHOP_ONLY)
def test_no_webshop_vocabulary_reaches_the_alfworld_editor(messages, word):
    for role, text in ((m["role"], m["content"]) for m in messages):
        assert word.lower() not in text.lower(), (
            f"the ALFWorld editor's {role} message still says {word!r}"
        )


def test_the_alfworld_prompt_quotes_alfworlds_step_ceiling_not_webshops(messages):
    system = messages[0]["content"]
    assert "`max_steps`: int in [4, 50]" in system
    assert "clamps steps at 50" in system


def test_the_packet_drops_the_commit_rate_line_where_there_is_no_commit(messages):
    user = messages[1]["content"]
    # The end-reason tally carries the same number for a binary environment, and
    # `completed` is where it is stated.
    assert "of episodes" not in user
    assert "`completed`: 1 of 2" in user
    assert "the simulation ignored this command" in user


def a_long_first_observation(prose_repeats: int) -> Trajectory:
    trajectory = a_trajectory(won=False)
    prose = "You arrive at desk 1. " + "There is a great deal of clutter here. " * prose_repeats
    long_turn = Turn(
        index=0,
        raw_response="go to desk 1",
        action="go to desk 1",
        action_type="go",
        action_recognised=True,
        page_type="navigating",
        observation=f"{prose}\n\nAvailable commands: {COMMANDS}",
    )
    object.__setattr__(trajectory, "turns", [long_turn, *trajectory.turns[1:]])
    return trajectory


def test_a_truncated_alfworld_observation_keeps_all_of_its_commands():
    """The command list is at the end, and ALFWorld's observations always overrun.

    A plain head cut would leave the editor reading `blocked_actions` and refusal
    messages with no way to see what the policy could legally have said instead,
    on every single trace, which is the diagnosis the packet exists to support.
    So the list is paid for first and the room prose gets what is left.
    """
    rendered = render_packet(build_packet([a_long_first_observation(40)], max_obs_chars=900))

    assert f"Available commands: {COMMANDS}" in rendered, "the command list was cut"
    # And the head that remains is the part that says the search succeeded.
    assert "You arrive at desk 1." in rendered
    assert "more characters]" in rendered


def test_an_observation_whose_commands_alone_overrun_keeps_the_end_of_the_list():
    """The floor beneath the split, where there is no longer anything to protect."""
    rendered = render_packet(build_packet([a_long_first_observation(40)], max_obs_chars=120))

    assert "inventory; look; help" in rendered
    assert "You arrive at desk 1." not in rendered
    assert "more characters]" in rendered


def test_webshop_observations_are_still_one_undivided_piece():
    """The other side of the switch, so a marker leaking onto WebShop is caught."""
    assert editor_profile("webshop").essential_marker == ""
    assert editor_profile("alfworld").essential_marker.strip() == "Available commands:"


def test_the_action_space_ablation_renders_for_alfworld_too():
    for actions in (frozenset({"set_param"}), frozenset({"add_hook"}), None):
        prompt = system_prompt(benchmark="alfworld", allowed_actions=actions)
        assert "household" in prompt
        assert "store" not in prompt.lower()

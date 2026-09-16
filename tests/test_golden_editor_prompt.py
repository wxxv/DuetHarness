"""The editor's prompt, pinned verbatim per benchmark.

The prompt is the experiment's interface to the editor, not an implementation
detail. Every demonstration in the SFT corpus was written against a particular
wording, and the format-validity rate the editor reaches is a property of that
wording -- so a change to WebShop's prompt silently invalidates the corpus, and
the symptom appears rounds later as a fallen validity rate that looks like a
model problem.

Both benchmarks are pinned, for two different reasons. WebShop's corpus already
exists, so its rendering must survive every later refactor byte for byte.
ALFWorld's does not yet, and pinning it now is what makes a change to its prompt
arrive as a reviewable diff rather than as a quiet difference between the prompt
its corpus was written against and the prompt it is scored under.

Regenerate deliberately, never to make a test pass:

    DUET_REGENERATE_GOLDEN=1 python -m pytest tests/test_golden_editor_prompt.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from duet.harness.h0 import initial_harness
from duet.phase_e.packet import build_packet
from duet.phase_e.prompt import build_messages, system_prompt
from duet.rollout.trajectory import (
    END_COMPLETED,
    END_PURCHASED,
    END_STEP_BUDGET,
    Trajectory,
    Turn,
)

GOLDEN_DIR = Path(__file__).parent / "golden"
PROMPT_GOLDEN = GOLDEN_DIR / "editor_prompt.json"
REGENERATE = os.environ.get("DUET_REGENERATE_GOLDEN") == "1"

#: The configurations that select different branches of the prompt: everything,
#: parameters only, hooks without parameters, and a single hook action. The
#: action-space ablation runs these, so each is a prompt in its own right.
CONFIGURATIONS: dict[str, frozenset[str] | None] = {
    "all": None,
    "set_param_only": frozenset({"set_param"}),
    "hooks_only": frozenset({"add_hook", "replace_hook", "delete_hook"}),
    "add_hook_only": frozenset({"add_hook"}),
    "delete_hook_only": frozenset({"delete_hook"}),
}


def a_webshop_trajectory(*, won: bool) -> Trajectory:
    """A fixed episode, so the packet the user prompt renders is deterministic."""
    turns = [
        Turn(
            index=0,
            raw_response="search[red mug under 20 dollars]",
            action="search[red mug under 20 dollars]",
            action_type="search",
            action_recognised=True,
            page_type="search_results",
            observation="Page 1 (Total results: 50) [SEP] B01ABCDEFG [SEP] Red Mug [SEP] $12.99",
        ),
        Turn(
            index=1,
            raw_response="click[b01abcdefg]",
            action="click[b01abcdefg]",
            action_type="click",
            action_recognised=True,
            page_type="item_page",
            observation="Red Mug [SEP] Price: $12.99 [SEP] colour [SEP] red [SEP] blue",
        ),
        Turn(
            index=2,
            raw_response="click[buy now]" if won else "click[add to cart]",
            action="click[buy now]" if won else "click[add to cart]",
            action_type="click",
            action_recognised=won,
            page_type="done" if won else "item_page",
            done=won,
        ),
    ]
    return Trajectory(
        goal_index=7,
        benchmark="webshop",
        instruction_text="i need a red mug, and price lower than 20.00 dollars",
        harness_name="h0",
        harness_fingerprint="fixedfingerprint",
        turns=turns,
        reward=1.0 if won else 0.0,
        success=won,
        end_reason=END_PURCHASED if won else END_STEP_BUDGET,
        env_steps=len(turns),
        verifier_info={"r_type": 1.0, "r_att": 1.0, "r_option": 1.0, "r_price": 1.0}
        if won
        else {},
    )


def an_alfworld_trajectory(*, won: bool) -> Trajectory:
    """The same fixed shape, in ALFWorld's terms: search, take, place."""
    commands = "; ".join(f"go to drawer {i}" for i in range(1, 8)) + "; inventory; look; help"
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
                f"\n\nAvailable commands: {commands}"
            ),
        ),
        Turn(
            index=1,
            raw_response="take alarmclock 1 from desk 1",
            action="take alarmclock 1 from desk 1",
            action_type="take",
            action_recognised=True,
            page_type="carrying",
            observation=f"You pick up the alarmclock 1.\n\nAvailable commands: {commands}",
        ),
        Turn(
            index=2,
            raw_response="move alarmclock 1 to desk 1" if won else "put alarmclock 1 in desk 1",
            action="move alarmclock 1 to desk 1" if won else "put alarmclock 1 in desk 1",
            action_type="move" if won else None,
            action_recognised=won,
            page_type="carrying",
            done=won,
            observation=("You move the alarmclock 1 to the desk 1." if won else "Nothing happens."),
        ),
    ]
    return Trajectory(
        goal_index=7,
        benchmark="alfworld",
        instruction_text="put some alarmclock on desk.",
        harness_name="h0",
        harness_fingerprint="fixedfingerprint",
        turns=turns,
        reward=1.0 if won else 0.0,
        success=won,
        end_reason=END_COMPLETED if won else END_STEP_BUDGET,
        env_steps=len(turns),
    )


#: Per benchmark: the two episodes its packet is built from, and a phrase that
#: only that benchmark's prompt could contain. The phrase guards against a
#: snapshot that lost its body, which would otherwise compare equal to a golden
#: regenerated from the same bug.
BENCHMARKS = {
    "webshop": (a_webshop_trajectory, "search[query]"),
    "alfworld": (an_alfworld_trajectory, "move <object> to <place>"),
}


def snapshot(benchmark: str) -> dict[str, object]:
    build, _ = BENCHMARKS[benchmark]
    packet = build_packet([build(won=True), build(won=False)])
    return {
        "system": {
            name: system_prompt(benchmark=benchmark, allowed_actions=actions)
            for name, actions in CONFIGURATIONS.items()
        },
        "messages_all_actions": build_messages(packet, initial_harness(benchmark)),
    }


def current_snapshots() -> dict[str, object]:
    snapshots = {}
    for benchmark, (_, phrase) in BENCHMARKS.items():
        current = snapshot(benchmark)
        assert len(current["system"]["all"]) > 6000, f"{benchmark}'s prompt lost a section"
        assert phrase in current["system"]["all"], f"{benchmark}'s prompt is not {benchmark}'s"
        snapshots[benchmark] = current
    return snapshots


def test_regenerate_the_golden_prompts():
    if not REGENERATE:
        pytest.skip("set DUET_REGENERATE_GOLDEN=1 to rewrite the golden prompts")
    GOLDEN_DIR.mkdir(exist_ok=True)
    PROMPT_GOLDEN.write_text(
        json.dumps(current_snapshots(), indent=1, sort_keys=True, ensure_ascii=False) + "\n"
    )


@pytest.mark.parametrize("benchmark", sorted(BENCHMARKS))
def test_the_editor_prompt_is_byte_identical_to_golden(benchmark):
    if REGENERATE:
        pytest.skip("regenerating")
    current = snapshot(benchmark)
    expected = json.loads(PROMPT_GOLDEN.read_text())[benchmark]

    # Per configuration rather than whole-file: one failing assert on the full
    # prompt prints a diff nobody can read.
    for name in sorted(expected["system"]):
        assert current["system"][name] == expected["system"][name], (
            f"the {benchmark} editor system prompt changed for the {name!r} action space"
        )
    assert sorted(current["system"]) == sorted(expected["system"])
    assert current["messages_all_actions"] == expected["messages_all_actions"]

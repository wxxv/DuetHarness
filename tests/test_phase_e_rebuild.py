"""Rebuilding cold-start demonstrations from the teacher's saved replies.

The demonstrations written by the first collection run carry an empty thinking
block: the parser did not recognise reasoning that ran straight into `<patch>`,
and the record was assembled from the parsed halves. The replies themselves
survived in `proposals.jsonl`, so the corpus can be repaired without paying for
the rollouts again -- provided each demonstration is matched back to the reply
it actually came from, which is what these cover.
"""

from __future__ import annotations

import json

from duet.harness.patch import Patch
from duet.phase_e.editor import parse_response
from duet.phase_e.rebuild import rebuild_leg, rebuild_report, rebuilt_demonstration, reply_index

PATCH_JSON = json.dumps(
    {
        "description": "require a variant before buying",
        "actions": [
            {
                "type": "add_hook",
                "hook": "on_before_commit",
                "hook_id": "e.require",
                "code": "def hook(ctx, nb):\n    return None\n",
            }
        ],
    }
)

OTHER_PATCH_JSON = json.dumps(
    {
        "description": "check the price ceiling",
        "actions": [
            {
                "type": "add_hook",
                "hook": "on_before_commit",
                "hook_id": "e.price",
                "code": "def hook(ctx, nb):\n    return None\n",
            }
        ],
    }
)

REASONING = "1. the recurring failure\n2. the state in nb\n3. the hook\n4. the regression avoided"


def a_teacher_reply(patch_json: str = PATCH_JSON, reasoning: str = REASONING) -> str:
    """What the teacher sends: reasoning, no tags, straight into the patch."""
    return f"{reasoning}\n<patch>{patch_json}</patch>"


def an_emptied_candidate(patch_json: str = PATCH_JSON, batch_index: int = 0) -> dict:
    """What the first pass wrote: the same patch, with the reasoning gone."""
    patch = Patch.from_json(patch_json)
    return {
        "batch_index": batch_index,
        "reward": 0.0384,
        "messages": [{"role": "user", "content": "the evidence packet"}],
        "response": f"<think></think>\n<patch>{patch.to_json(indent=None)}</patch>",
    }


def test_a_rebuilt_demonstration_carries_the_reasoning_the_first_pass_dropped():
    replies = reply_index([{"batch_index": 0, "patch_id": Patch.from_json(PATCH_JSON).patch_id, "raw": a_teacher_reply()}])
    rebuilt = rebuilt_demonstration(an_emptied_candidate(), replies)
    assert rebuilt["response"].startswith(f"<think>{REASONING}</think>\n<patch>")


def test_a_rebuilt_demonstration_leaves_the_prompt_untouched():
    # The messages were rendered by the prompt as it stood at collection time.
    # Re-rendering them now would silently mix two prompt versions in one corpus.
    candidate = an_emptied_candidate()
    replies = reply_index([{"batch_index": 0, "patch_id": Patch.from_json(PATCH_JSON).patch_id, "raw": a_teacher_reply()}])
    rebuilt = rebuilt_demonstration(candidate, replies)
    assert rebuilt["messages"] == candidate["messages"]
    assert rebuilt["reward"] == candidate["reward"]


def test_a_demonstration_with_no_saved_reply_is_dropped_not_guessed():
    assert rebuilt_demonstration(an_emptied_candidate(), {}) is None


def test_a_reply_from_another_patch_is_not_borrowed():
    # Both legs sample the same packet indices, so batch_index alone collides.
    # Pairing a demonstration with someone else's reasoning would be invisible.
    replies = reply_index(
        [{"batch_index": 0, "patch_id": Patch.from_json(OTHER_PATCH_JSON).patch_id, "raw": a_teacher_reply(OTHER_PATCH_JSON)}]
    )
    assert rebuilt_demonstration(an_emptied_candidate(), replies) is None


def test_a_reply_that_also_lacks_reasoning_yields_no_demonstration():
    replies = reply_index(
        [{"batch_index": 0, "patch_id": Patch.from_json(PATCH_JSON).patch_id, "raw": f"<patch>{PATCH_JSON}</patch>"}]
    )
    assert rebuilt_demonstration(an_emptied_candidate(), replies) is None


def test_two_legs_that_proposed_the_same_patch_keep_their_own_reasoning(tmp_path):
    # Not hypothetical: three patch ids occur in two legs each, because a
    # teacher shown two different harnesses can answer with the same edit.
    # One reply index spanning the legs would hand one leg's reasoning to the
    # other, and both records would still look perfectly well formed.
    legs = {"h0_a": "1. the first leg saw a search loop", "nagging": "1. the second leg saw nagging"}
    for name, reasoning in legs.items():
        leg = tmp_path / name
        leg.mkdir()
        (leg / "proposals.jsonl").write_text(
            json.dumps(
                {
                    "batch_index": 0,
                    "patch_id": Patch.from_json(PATCH_JSON).patch_id,
                    "raw": a_teacher_reply(reasoning=reasoning),
                }
            )
            + "\n"
        )
        (leg / "sft_candidates.jsonl").write_text(json.dumps(an_emptied_candidate()) + "\n")

    for name, reasoning in legs.items():
        records, dropped = rebuild_leg(tmp_path / name)
        assert dropped == 0
        assert parse_response(records[0]["response"]).think == reasoning


def test_the_report_records_the_reasoning_that_came_back():
    # The number this whole pass exists to move, so it is the one that has to
    # be on disk next to the corpus rather than only in a terminal.
    records = [
        {"response": f"<think>one two three</think>\n<patch>{PATCH_JSON}</patch>"},
        {"response": f"<think>one two three four five</think>\n<patch>{PATCH_JSON}</patch>"},
    ]
    report = rebuild_report({"h0_a": 2}, dropped=1, records=records)
    assert report["total"] == 2
    assert report["dropped"] == 1
    assert report["per_leg"] == {"h0_a": 2}
    assert report["reasoning_words"]["median"] == 5
    assert report["reasoning_words"]["min"] == 3


def test_the_report_counts_no_demonstration_without_reasoning():
    # An empty block passing this check is the regression that started all of
    # this, so the report asserts its absence rather than describing it.
    records = [{"response": f"<think>one two</think>\n<patch>{PATCH_JSON}</patch>"}]
    assert rebuild_report({"h0_a": 1}, dropped=0, records=records)["without_reasoning"] == 0


def test_the_rebuilt_patch_is_the_one_that_was_scored():
    replies = reply_index([{"batch_index": 0, "patch_id": Patch.from_json(PATCH_JSON).patch_id, "raw": a_teacher_reply()}])
    rebuilt = rebuilt_demonstration(an_emptied_candidate(), replies)
    assert parse_response(rebuilt["response"]).patch.patch_id == Patch.from_json(PATCH_JSON).patch_id

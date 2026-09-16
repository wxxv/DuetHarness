"""The editor's prompt and the parser that reads it back.

The parser is where a probe silently turns into a measurement of formatting, so
most of these are the shapes real models actually emit: fences round the JSON,
prose before the tag, a closing tag that never arrives.
"""

from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace

import pytest

from duet.config import EDITOR_MODEL, POLICY_MODEL
from duet.harness.h0 import initial_harness
from duet.harness.hooks import HOOK_NAMES, PARAM_SPECS
from duet.harness.patch import ALL_ACTIONS, validate_patch
from duet.phase_e.editor import (
    Proposal,
    StaticEditor,
    TinkerEditorConfig,
    _completion_text,
    demonstration_response,
    extract_json_object,
    normalise_prefilled,
    parse_response,
    proposal_from_reply,
)
from duet.train.sft import SFTConfig, close_think_block, strip_opening_think
from duet.phase_e.packet import build_packet
from duet.phase_e.probe import _sft_record
from duet.phase_e.reward import PatchScore
from duet.harness.sandbox import MAX_SOURCE_CHARS
from duet.phase_e.prompt import (
    SOFT_TARGET_SOURCE_CHARS,
    build_messages,
    system_prompt,
    user_prompt,
)
from duet.rollout.trajectory import END_PURCHASED, Trajectory, Turn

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


def a_trajectory(goal_index: int = 1500) -> Trajectory:
    return Trajectory(
        goal_index=goal_index,
        instruction_text="i want a black speaker, and price lower than 50.00 dollars",
        harness_name="h0",
        harness_fingerprint="abc123",
        turns=[
            Turn(
                index=0,
                raw_response="search[speaker]",
                action="search[speaker]",
                action_type="search",
                action_recognised=True,
                observation="Page 1 (Total results: 50)",
                page_type="search_results",
            )
        ],
        reward=0.5,
        end_reason=END_PURCHASED,
        env_steps=1,
    )


# -- parsing -----------------------------------------------------------------


def test_the_documented_shape_parses():
    proposal = parse_response(f"<think>because X</think><patch>{PATCH_JSON}</patch>")
    assert proposal.parsed
    assert proposal.think == "because X"
    assert proposal.patch.actions[0]["hook_id"] == "e.require"


def test_a_markdown_fence_round_the_json_is_tolerated():
    raw = f"<think>t</think><patch>\n```json\n{PATCH_JSON}\n```\n</patch>"
    assert parse_response(raw).parsed


def test_prose_outside_the_tags_is_ignored():
    raw = f"Sure, here you go.\n<think>t</think>\n<patch>{PATCH_JSON}</patch>\nHope that helps!"
    assert parse_response(raw).parsed


def test_an_unclosed_patch_tag_still_yields_the_patch():
    assert parse_response(f"<think>t</think><patch>{PATCH_JSON}").parsed


def test_a_bare_object_with_no_tags_at_all_is_accepted():
    assert parse_response(PATCH_JSON).parsed


def test_thinking_without_tags_does_not_swallow_the_patch():
    raw = f"<think>I will add a hook returning {{'kind': 'inject_guidance'}}</think>\n{PATCH_JSON}"
    proposal = parse_response(raw)
    assert proposal.parsed
    assert proposal.patch.actions[0]["type"] == "add_hook"


def test_a_reply_split_into_thinking_and_text_parts_keeps_both():
    # How a Tinker renderer hands back a reply: it reads `</think>` as the end of
    # the model's native reasoning channel and splits there, consuming the tags.
    # Keeping only the text part would drop the reasoning that the cold-start
    # demonstrations are made of, and it fails silently -- the patch still parses.
    message = {
        "content": [
            {"type": "thinking", "thinking": "<think>the agent never picks a variant"},
            {"type": "text", "text": f"<patch>{PATCH_JSON}</patch>"},
        ]
    }
    proposal = parse_response(_completion_text(message))
    assert proposal.parsed
    assert proposal.think == "the agent never picks a variant"


def test_a_plain_string_reply_is_passed_through_unchanged():
    assert _completion_text({"content": "<patch>{}</patch>"}) == "<patch>{}</patch>"


def test_a_reply_that_continues_an_open_thinking_block_parses():
    # What `prefill_think_patch` actually produces: the template opened <think>,
    # so the reply only closes it. The opening tag is never in the completion.
    raw = f"the agent never picks a variant</think>\n<patch>{PATCH_JSON}</patch>"
    proposal = parse_response(raw)
    assert proposal.parsed
    assert proposal.think == "the agent never picks a variant"


def test_a_self_opened_reply_still_parses():
    # The teacher reaches us through a plain chat endpoint with no prefill, so it
    # writes its own tag. Both conventions have to read on one code path.
    raw = f"<think>reasoning</think><patch>{PATCH_JSON}</patch>"
    assert parse_response(raw).think == "reasoning"


def test_reasoning_that_runs_straight_into_the_patch_is_still_reasoning():
    # What the teacher actually sends. Told its thinking block is already open,
    # it writes neither tag: the reply opens with the reasoning and goes straight
    # to <patch>. Reading that as "no reasoning" is silent -- the patch still
    # parses and scores -- and it emptied the thinking half of all 133
    # cold-start demonstrations.
    raw = f"1. the agent re-searches from the results page\n2. block it\n\n<patch>{PATCH_JSON}</patch>"
    proposal = parse_response(raw)
    assert proposal.parsed
    assert proposal.think == "1. the agent re-searches from the results page\n2. block it"


def test_a_patch_with_nothing_before_it_gains_no_reasoning():
    # The other half of the contract: <patch> as a boundary only recovers text
    # that is actually there, and must not fabricate a block when it is not.
    assert parse_response(f"<patch>{PATCH_JSON}</patch>").think == ""


# -- cold-start demonstrations -----------------------------------------------


def a_proposal(raw: str) -> Proposal:
    return parse_response(raw)


def test_a_demonstration_keeps_the_reasoning_the_teacher_wrote():
    reasoning = "1. the recurring failure\n2. the state in nb\n3. which hook owns it\n4. the regression avoided"
    body = demonstration_response(a_proposal(f"{reasoning}\n<patch>{PATCH_JSON}</patch>"))
    assert body.startswith(f"<think>{reasoning}</think>\n<patch>")
    assert body.endswith("</patch>")


def test_a_demonstration_without_reasoning_is_refused_rather_than_emptied():
    # The bug this whole change exists for. An empty block is a valid-looking
    # demonstration that teaches the editor to skip reasoning, and it reaches
    # the training set without anything failing.
    assert demonstration_response(a_proposal(f"<patch>{PATCH_JSON}</patch>")) is None


def test_a_demonstration_keeps_the_bullets_rather_than_flattening_them():
    # The prompt asks for four short bullets, so the demonstrations have to be
    # four short bullets. Folding them into one paragraph trains the editor
    # against the format its own prompt requests.
    reasoning = "1. first\n2. second"
    body = demonstration_response(a_proposal(f"{reasoning}\n<patch>{PATCH_JSON}</patch>"))
    assert "1. first\n2. second" in body


def test_a_proposal_whose_patch_never_parsed_is_not_a_demonstration():
    # Reasoning alone is not a demonstration: there is no target to imitate.
    assert demonstration_response(a_proposal("1. reasoning\n<patch>not json</patch>")) is None


def test_a_refused_demonstration_never_reaches_the_training_file():
    # A patch can score well and still be unusable as a demonstration. The
    # scoring path and the imitation path disagree here on purpose.
    row = {"batch": SimpleNamespace(index=3), "messages": [{"role": "user", "content": "x"}]}
    score = PatchScore(patch_id="p1", ok=True, complete=True, reward=0.1)
    assert _sft_record(row, a_proposal(f"<patch>{PATCH_JSON}</patch>"), score) is None


def test_a_demonstration_carries_the_prompt_the_editor_will_be_run_under():
    # The set_param leg withdraws every other action to get a teacher to reach
    # for a parameter at all. That restriction is a sampling device: the
    # trained editor never sees it, so archiving the narrowed prompt teaches
    # nothing about choosing a parameter when hooks are also on offer. The
    # first collection stored its eight that way, leaving the editor with no
    # set_param example under the prompt it is actually given.
    row = {
        "batch": SimpleNamespace(index=3),
        "messages": [{"role": "system", "content": "narrowed, for sampling"}],
        "demonstration_messages": [{"role": "system", "content": "the full action space"}],
    }
    score = PatchScore(patch_id="p1", ok=True, complete=True, reward=0.1)
    record = _sft_record(row, a_proposal(f"1. the failure\n<patch>{PATCH_JSON}</patch>"), score)
    assert record["messages"][0]["content"] == "the full action space"


def test_a_stray_tag_in_the_reasoning_does_not_nest_a_second_block():
    # A teacher that writes its own <think> inside reasoning we are about to
    # wrap in <think> produces a nested block, and the renderer then reads the
    # reply's boundaries in the wrong place.
    body = demonstration_response(a_proposal(f"a <think>b</think> c</think>\n<patch>{PATCH_JSON}</patch>"))
    assert body.count("<think>") == 1
    assert body.count("</think>") == 1


def test_a_bare_patch_is_not_given_a_thinking_block():
    assert normalise_prefilled(PATCH_JSON) == PATCH_JSON


def test_the_prompt_tells_the_editor_its_thinking_block_is_already_open():
    # Train/sample drift here is silent: the model nests a second <think> inside
    # the template's and format validity falls with nothing in the logs.
    protocol = system_prompt().split("## How to answer")[1]
    assert "already open" in protocol
    assert "</think>" in protocol
    assert "<think>\n" not in protocol, "the reply must not open its own block"


def test_cold_start_strips_the_opening_tag_the_template_supplies():
    assert strip_opening_think("<think>reasoning</think>\n<patch>{}</patch>") == (
        "reasoning</think>\n<patch>{}</patch>"
    )


def test_cold_start_leaves_a_reply_with_no_thinking_block_alone():
    # Policy demonstrations are trajectories, not patches, and carry no block.
    assert strip_opening_think("click[buy now]") == "click[buy now]"


def test_cold_start_closes_a_thinking_block_the_teacher_left_open():
    # The teacher reasons in bullets and then goes straight to the patch. The
    # demonstration is good; only the boundary between its halves is missing,
    # and without it the renderer reads the whole reply as thinking.
    closed = close_think_block("1. the failure\n2. the plan\n\n<patch>{}</patch>")
    assert closed == "1. the failure\n2. the plan\n</think>\n<patch>{}</patch>"


def test_cold_start_does_not_add_a_second_closing_tag():
    already = "reasoning</think>\n<patch>{}</patch>"
    assert close_think_block(already) == already


def test_cold_start_leaves_a_bare_patch_without_a_thinking_block():
    # Nothing was reasoned, so there is no block to close: inserting a tag here
    # would fabricate an empty one and teach the editor to emit it.
    assert close_think_block("<patch>{}</patch>") == "<patch>{}</patch>"


def test_cold_start_leaves_a_policy_trajectory_alone():
    assert close_think_block("click[buy now]") == "click[buy now]"


def test_cold_start_trains_and_samples_the_editor_under_one_renderer():
    # These two defaults are a matched pair. Train under one renderer and sample
    # under another and the token layout differs between the two, which does not
    # raise anything -- the model just stops producing what it was fitted to
    # produce. That is how the editor lost its <think> block once already.
    assert SFTConfig().renderer_name == TinkerEditorConfig().renderer_name
    assert SFTConfig().base_model == TinkerEditorConfig().base_model


def test_the_editor_does_not_inherit_the_policys_disable_thinking_renderer():
    # The policy disables thinking to keep multi-turn episodes affordable, which
    # ends a prompt with an already-closed empty <think>. The editor is asked to
    # reason inside <think>, so it needs a renderer that leaves the block open.
    assert EDITOR_MODEL.renderer_name != POLICY_MODEL.renderer_name
    assert "disable_thinking" not in EDITOR_MODEL.renderer_name


def test_braces_inside_hook_code_do_not_truncate_the_object():
    # Every real hook returns a dict literal, so this is the common case, not an
    # edge one: a parser that scans for the last brace cuts the patch in half.
    code = 'def hook(ctx, nb):\n    if ctx["budget"]["steps_left"] < 2:\n        return {"kind": "inject_guidance", "message": "buy now"}\n    return None\n'
    payload = json.dumps(
        {"actions": [{"type": "add_hook", "hook": "on_before_decision", "code": code}]}
    )
    proposal = parse_response(f"<patch>{payload}</patch>")
    assert proposal.parsed
    assert proposal.patch.actions[0]["code"] == code


def test_a_string_containing_a_brace_does_not_confuse_the_scanner():
    text = '{"a": "} not the end", "b": {"c": 1}}  trailing'
    assert extract_json_object(text) == '{"a": "} not the end", "b": {"c": 1}}'


def test_an_escaped_quote_does_not_end_the_string():
    text = r'{"a": "she said \"hi\" }", "b": 2} rest'
    assert json.loads(extract_json_object(text))["b"] == 2


def test_a_response_with_no_json_reports_why():
    proposal = parse_response("<think>I refuse.</think><patch>nothing here</patch>")
    assert not proposal.parsed
    assert "no patch JSON" in proposal.parse_error


def test_malformed_patch_content_is_reported_not_repaired():
    proposal = parse_response('<patch>{"actions": []}</patch>')
    assert not proposal.parsed
    assert "non-empty" in proposal.parse_error


def test_an_unclosed_object_is_reported():
    proposal = parse_response('<patch>{"actions": [{"type": "add_hook"</patch>')
    assert not proposal.parsed


# -- prompt ------------------------------------------------------------------


def test_every_hook_point_and_parameter_is_documented():
    text = system_prompt()
    for name in HOOK_NAMES:
        assert f"`{name}`" in text
    for name in PARAM_SPECS:
        assert f"`{name}`" in text
    for action in ALL_ACTIONS:
        assert action in text


def test_a_narrowed_action_space_is_stated_in_the_prompt():
    text = system_prompt(allowed_actions={"set_param"})
    assert "Enabled in this configuration: `set_param`." in text


def test_the_prompt_states_the_parameter_ranges_from_the_spec():
    text = system_prompt()
    kind, low, high, _default = PARAM_SPECS["max_steps"]
    assert f"in [{low}, {high}]" in text


def test_the_user_prompt_shows_the_installed_hooks_verbatim():
    spec = initial_harness()
    packet = build_packet([a_trajectory()])
    text = user_prompt(packet, spec)
    for entry in spec.hooks:
        assert entry.hook_id in text
        assert entry.code.splitlines()[0] in text


def test_the_prompt_carries_no_verifier_derived_field():
    packet = build_packet([a_trajectory()])
    text = "\n".join(m["content"] for m in build_messages(packet, initial_harness()))
    assert "0.5" not in text.split("## Batch evidence")[1]
    assert "verifier" not in text.lower()


def test_the_response_protocol_is_stated():
    text = system_prompt()
    assert "<think>" in text and "<patch>" in text


def test_the_prompt_gives_each_hook_a_role_in_one_intervention():
    # The editor's format failures cluster in long code: an unmatched bracket 23
    # lines into a single block, a comma missing 2800 characters into the JSON.
    # Saying which hook owns which part of the logic is what keeps each block
    # short enough to come out syntactically whole.
    design = system_prompt().split("## How the hooks work together")[1].split("## Parameters")[0]
    for name in HOOK_NAMES:
        assert f"`{name}`" in design, f"{name} has no stated role in the lifecycle"


def test_the_prompt_asks_for_less_code_than_the_sandbox_would_accept():
    # The sandbox ceiling is per hook, so a patch can sit under it and still be
    # long enough to go wrong. What keeps a patch parseable is a target for the
    # whole thing, which is a different number from the limit that rejects it.
    assert SOFT_TARGET_SOURCE_CHARS < MAX_SOURCE_CHARS
    assert str(SOFT_TARGET_SOURCE_CHARS) in system_prompt()


def test_the_prompt_constrains_the_shape_of_the_reasoning():
    # An open-ended thinking block is where the editor drifts into drafting the
    # patch twice, once in prose and once in JSON, and the two disagree.
    protocol = system_prompt().split("## How to answer")[1]
    assert "four bullets" in protocol
    assert "no JSON among them" in protocol


def test_the_full_action_space_leaves_room_to_reason_about_a_parameter():
    # Two of the four bullets -- what you will track in `nb`, which hook owns
    # which part -- cannot be answered by a patch that only moves a parameter,
    # so asking for them is asking for a hook. The first collection drew zero
    # `set_param` from 36 h0 packets and eight from a leg where every other
    # action had been withdrawn: the shape chose that, not the teacher.
    protocol = system_prompt().split("## How to answer")[1]
    parameter_path = protocol.split("only moves a parameter")[1]
    assert "`nb`" not in parameter_path
    assert "hook" not in parameter_path


def test_the_skeleton_does_not_spell_out_the_reasoning_it_asks_for():
    # A skeleton whose thinking half is a literal four-item list comes back as a
    # four-item list and nothing else, closing tag included. The shape belongs
    # next to the skeleton, not inside it.
    protocol = system_prompt().split("## How to answer")[1]
    skeleton = protocol.split("```")[1]
    assert "</think>" in skeleton and "<patch>" in skeleton
    assert "1. the recurring failure" not in skeleton


def test_a_restricted_configuration_drops_the_vocabulary_it_withdrew():
    # A teacher shown the whole hook vocabulary and one line withdrawing it goes
    # on writing hooks: asked for set_param alone it spent 12 of 13 actions on
    # add_hook and replace_hook, and all 8 patches were rejected. The withdrawn
    # half of the manual has to leave with the actions.
    text = system_prompt(allowed_actions=["set_param"])
    assert "add_hook" not in text and "replace_hook" not in text
    assert "## Hook points" not in text and "## Sandbox" not in text
    assert "## Parameters" in text and "set_param" in text


def test_a_restricted_configuration_says_a_stray_action_costs_the_patch():
    # Validation is all-or-nothing, which nothing about the format implies: an
    # otherwise good set_param sitting beside one hook is discarded with it.
    text = system_prompt(allowed_actions=["set_param"])
    assert "rejected whole" in text
    # And the warning is noise where nothing is withdrawn.
    assert "rejected whole" not in system_prompt()


def test_a_restricted_configuration_asks_for_reasoning_it_can_act_on():
    # Bullets about which hook owns which part of the logic invite the hook.
    protocol = system_prompt(allowed_actions=["set_param"]).split("## How to answer")[1]
    assert "three short bullets" in protocol
    assert "hook" not in protocol
    assert "no JSON among them" in protocol


def test_the_closing_instruction_follows_the_action_space():
    # The last thing the editor reads, so a hook named here outweighs a section
    # deleted 4000 characters earlier. The harness listing above it still names
    # its installed hooks -- that is the thing being diagnosed, not an offer.
    packet, spec = build_packet([a_trajectory()]), initial_harness()
    restricted = user_prompt(packet, spec, allowed_actions=["set_param"]).rsplit("---", 1)[1]
    assert "hook" not in restricted
    assert "hook" in user_prompt(packet, spec).rsplit("---", 1)[1]


def test_the_full_prompt_does_not_move_without_a_recollection():
    # Every demonstration carries this prompt verbatim in its system turn, so a
    # byte moving here splits the corpus in two: half answering one set of
    # instructions, half another. Narrowing it under a restriction is free.
    #
    # It last moved to offer the parameter reasoning shape, which retired the
    # 133 demonstrations collected before it. That was affordable only because
    # the full-split collection was already going to replace them; on its own
    # the change would not have been worth the recollection.
    digest = hashlib.sha256(system_prompt().encode()).hexdigest()
    assert digest.startswith("99c057df151aa31f"), (
        "the unrestricted prompt changed; either revert it or recollect the "
        "demonstrations, which cost about $120 and six hours"
    )


def test_the_editor_is_asked_for_one_intervention_not_one_hook():
    # These are easy to conflate and the prompt used to: "prefer a single
    # well-aimed hook" reads as "put it all in one block", which is exactly the
    # long-code failure mode. What must stay singular is the intervention.
    text = user_prompt(build_packet([a_trajectory()]), initial_harness())
    assert "single well-aimed hook" not in text
    assert "not a second hook" in text


# -- the client protocol -----------------------------------------------------


async def test_the_static_editor_replays_responses_in_order():
    editor = StaticEditor(responses=[f"<patch>{PATCH_JSON}</patch>", "no patch here"])
    proposals = await editor.propose([{"role": "user", "content": "x"}], k=2)
    assert [p.parsed for p in proposals] == [True, False]
    assert len(editor.calls) == 1


async def test_a_parsed_patch_reaches_validation_intact():
    editor = StaticEditor(responses=[f"<think>t</think><patch>{PATCH_JSON}</patch>"])
    proposal = (await editor.propose([{"role": "user", "content": "x"}], k=1))[0]
    report = validate_patch(proposal.patch, initial_harness())
    assert report.ok, report.reason


@pytest.mark.parametrize("hook_code", ["import os\ndef hook(ctx, nb):\n    return None", "not python"])
async def test_an_unsandboxable_hook_parses_but_fails_validation(hook_code):
    payload = json.dumps(
        {"actions": [{"type": "add_hook", "hook": "on_before_commit", "code": hook_code}]}
    )
    proposal = parse_response(f"<patch>{payload}</patch>")
    assert proposal.parsed
    assert not validate_patch(proposal.patch, initial_harness()).ok


# -- reading the endpoint's reply --------------------------------------------


def a_reply(text: str, *, finish_reason: str = "stop", **message: object) -> dict:
    """What an OpenAI-compatible endpoint returns for one completion."""
    return {"choices": [{"finish_reason": finish_reason, "message": {"content": text, **message}}]}


def test_a_reply_cut_off_at_the_token_limit_says_so_rather_than_blaming_the_format():
    # The two failures need different fixes -- raise max_tokens, or rewrite the
    # prompt -- and both arrive as a patch that would not parse. Reading only
    # the text cannot tell them apart, so the count of one silently inflates
    # the other and a 660-proposal run reports a formatting problem it hasn't got.
    proposal = proposal_from_reply(
        a_reply("1. the recurring failure\n<patch>{\"description\": \"half a", finish_reason="length"),
        index=0,
        max_tokens=4096,
    )
    assert proposal.patch is None
    assert proposal.truncated
    assert "4096" in proposal.parse_error


def test_a_complete_patch_is_kept_even_if_the_reply_ran_on_past_it():
    # The patch closed before the limit did, so it is as good as any other.
    text = f"reasoning here\n<patch>{PATCH_JSON}</patch>\nand then some trailing"
    proposal = proposal_from_reply(a_reply(text, finish_reason="length"), index=0, max_tokens=4096)
    assert proposal.patch is not None
    assert proposal.truncated


def test_an_ordinary_reply_is_not_marked_truncated():
    proposal = proposal_from_reply(a_reply(f"reasoning\n<patch>{PATCH_JSON}</patch>"), index=0, max_tokens=4096)
    assert proposal.patch is not None
    assert not proposal.truncated
    assert proposal.parse_error == ""


def test_a_separate_reasoning_channel_still_fills_the_thinking_block():
    # Some endpoints put chain-of-thought beside the content instead of in
    # <think>. Losing it would cost the demonstration its reasoning half.
    reply = a_reply(f"<patch>{PATCH_JSON}</patch>", reasoning_content="  the recurring failure  ")
    assert proposal_from_reply(reply, index=0, max_tokens=4096).think == "the recurring failure"


def test_token_counts_come_back_from_the_usage_block():
    reply = a_reply(f"x\n<patch>{PATCH_JSON}</patch>")
    reply["usage"] = {"prompt_tokens": 8801, "completion_tokens": 673}
    proposal = proposal_from_reply(reply, index=3, max_tokens=4096)
    assert (proposal.prompt_tokens, proposal.completion_tokens, proposal.index) == (8801, 673, 3)

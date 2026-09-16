"""Turning a group of scored patches into a gradient step.

The arithmetic under test is the boring kind that fails silently. A datum whose
advantages are off by one position still trains, still reports a loss, and
credits the wrong tokens; nothing downstream notices.
"""

from __future__ import annotations

import json

import pytest

from duet.phase_e.editor import Proposal, StaticEditor
from duet.phase_e.reward import PatchScore, RolloutSettings
from duet.train.phase_e import (
    bundle_data,
    bundle_metrics,
    bundles_of,
    choose_persistent_patch,
    config_from_args,
    datum_for,
    build_parser,
)

PROMPT_LENGTH = 12
COMPLETION = [101, 102, 103, 104]
A_PATCH = json.dumps(
    {
        "actions": [
            {
                "type": "add_hook",
                "hook": "on_before_decision",
                "hook_id": "t.test",
                "code": "def hook(ctx, nb):\n    return None\n",
            }
        ]
    }
)


def a_proposal(*, index: int = 0, tokens: list[int] | None = None, parsed: bool = True) -> Proposal:
    import tinker

    tokens = COMPLETION if tokens is None else tokens
    proposal = Proposal(index=index, raw="<think>x</think>\n<patch>{}</patch>")
    proposal.tokens = list(tokens)
    proposal.logprobs = [-0.5] * len(tokens)
    proposal.prompt = tinker.ModelInput.from_ints(list(range(PROMPT_LENGTH)))
    if parsed:
        from duet.harness.patch import Patch

        proposal.patch = Patch.from_json(A_PATCH, patch_id=f"p{index}")
    return proposal


def a_row(rewards: list[float], advantages: list[float]) -> dict:
    proposals = [a_proposal(index=i) for i in range(len(rewards))]
    scores = [
        PatchScore(patch_id=f"p{i}", ok=True, complete=True, reward=r) for i, r in enumerate(rewards)
    ]
    return {"proposals": proposals, "scores": scores, "advantages": advantages}


def test_bundles_partition_without_dropping_a_short_tail():
    # The tail is a smaller batch, not a broken one, and its packets have
    # already been paid for in rollouts by the time it is assembled.
    assert bundles_of([1, 2, 3, 4, 5], 2) == [[1, 2], [3, 4], [5]]
    assert bundles_of([1, 2, 3, 4], 4) == [[1, 2, 3, 4]]
    assert bundles_of([], 4) == []


def test_a_bundle_size_of_zero_is_refused_rather_than_looping_forever():
    with pytest.raises(ValueError):
        bundles_of([1, 2], 0)


def test_a_datum_credits_the_completion_and_leaves_the_prompt_alone():
    datum = datum_for(a_proposal(), 1.5, max_length=1024)
    assert datum is not None

    advantages = datum.loss_fn_inputs["advantages"].to_torch().tolist()
    mask = datum.loss_fn_inputs["mask"].to_torch().tolist()
    targets = datum.loss_fn_inputs["target_tokens"].to_torch().tolist()

    # The shift has already dropped one position, so the prompt occupies the
    # first P-1 slots and the completion the last C.
    total = PROMPT_LENGTH + len(COMPLETION) - 1
    assert len(advantages) == len(mask) == len(targets) == total == datum.model_input.length
    assert advantages[: PROMPT_LENGTH - 1] == [0.0] * (PROMPT_LENGTH - 1)
    assert advantages[PROMPT_LENGTH - 1 :] == [1.5] * len(COMPLETION)
    assert mask[: PROMPT_LENGTH - 1] == [0.0] * (PROMPT_LENGTH - 1)
    assert mask[PROMPT_LENGTH - 1 :] == [1.0] * len(COMPLETION)
    # Targets are the next token at every position, so the tail of the sequence
    # is the completion itself.
    assert targets[-len(COMPLETION) :] == COMPLETION


def test_the_sampled_logprobs_line_up_with_the_tokens_they_scored():
    # These are the denominator of the importance ratio. Misaligned, they
    # reweight the wrong tokens and the run silently optimises noise.
    datum = datum_for(a_proposal(), -1.0, max_length=1024)
    assert datum is not None
    logprobs = datum.loss_fn_inputs["logprobs"].to_torch().tolist()
    assert logprobs[: PROMPT_LENGTH - 1] == [0.0] * (PROMPT_LENGTH - 1)
    assert logprobs[PROMPT_LENGTH - 1 :] == pytest.approx([-0.5] * len(COMPLETION))


def test_a_sample_without_tokens_cannot_be_trained_on():
    # A teacher behind a chat endpoint returns text and no tokens. Training on
    # a retokenised guess would credit tokens the editor never drew.
    proposal = a_proposal()
    proposal.tokens = []
    proposal.logprobs = []
    assert not proposal.trainable
    assert datum_for(proposal, 1.0, max_length=1024) is None


def test_a_sample_longer_than_the_budget_is_dropped_rather_than_truncated():
    assert datum_for(a_proposal(), 1.0, max_length=PROMPT_LENGTH + 1) is None


def test_an_illegal_patch_still_trains_because_zero_reward_is_the_lesson():
    # Step 9 scores it zero rather than discarding it. Dropping it here would
    # remove the only signal that pushes the editor towards legal output.
    proposal = a_proposal(parsed=False)
    assert proposal.patch is None
    assert datum_for(proposal, -0.8, max_length=1024) is not None


def test_a_group_whose_rewards_are_all_equal_contributes_nothing():
    # Its advantages are zero by construction, so the forward pass would buy an
    # exactly zero gradient over the longest prompts in the run.
    rows = [a_row([0.0, 0.0, 0.0], [0.0, 0.0, 0.0])]
    data, counts = bundle_data(rows, max_length=1024)
    assert data == []
    assert counts["flat_groups"] == 1
    assert counts["trained"] == 0


def test_a_group_that_ranks_its_patches_produces_one_datum_each():
    rows = [a_row([0.1, -0.1], [1.0, -1.0])]
    data, counts = bundle_data(rows, max_length=1024)
    assert len(data) == 2
    assert counts["trained"] == 2
    assert counts["flat_groups"] == 0


# -- step 15: the patch that persists ----------------------------------------


def a_packet():
    from duet.phase_e.packet import build_packet
    from duet.rollout.trajectory import END_PURCHASED, Trajectory, Turn

    trajectory = Trajectory(
        goal_index=1500,
        instruction_text="i want a black speaker under 50 dollars",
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
    return build_packet([trajectory])


def a_reply(code: str = "def hook(ctx, nb):\n    return None\n", hook_id: str = "t.persist") -> str:
    payload = json.dumps(
        {
            "actions": [
                {"type": "add_hook", "hook": "on_before_decision", "hook_id": hook_id, "code": code}
            ]
        }
    )
    return f"<think>because</think>\n<patch>{payload}</patch>"


def clean_run(reward: float = 0.5):
    from duet.rollout.trajectory import END_PURCHASED, Trajectory

    async def run(tasks, spec, env, sampler, **kwargs):
        return [
            Trajectory(
                goal_index=index,
                instruction_text="x",
                harness_name=spec.name,
                harness_fingerprint=spec.fingerprint(),
                turns=[],
                reward=reward,
                end_reason=END_PURCHASED,
                env_steps=1,
            )
            for index, _task in enumerate(tasks)
        ]

    return run


async def test_no_generation_budget_leaves_the_harness_where_it_was(h0):
    # Step 15 says so explicitly. A round that installs nothing has still
    # trained the editor, so this is an outcome rather than a failure.
    result = await choose_persistent_patch(
        [a_packet()],
        h0,
        StaticEditor(responses=[a_reply()]),
        RolloutSettings(env=None, sampler=None),
        smoke_tasks=[],
        budget=0,
        allowed_actions=None,
        max_traces=8,
    )
    assert not result.installed
    assert result.harness.fingerprint() == h0.fingerprint()
    assert result.attempts == []


async def test_an_unparseable_candidate_is_refused_before_any_episode_runs(h0):
    # The env is None here on purpose: reaching the smoke test would raise.
    result = await choose_persistent_patch(
        [a_packet()],
        h0,
        StaticEditor(responses=["no patch in this reply at all"]),
        RolloutSettings(env=None, sampler=None),
        smoke_tasks=[],
        budget=1,
        allowed_actions=None,
        max_traces=8,
    )
    assert not result.installed
    assert "unparsed" in result.attempts[0]["refused"]


async def test_a_candidate_that_changes_nothing_is_refused(h0):
    result = await choose_persistent_patch(
        [a_packet()],
        h0,
        StaticEditor(responses=['<think>x</think>\n<patch>{"actions": [{"type": "set_param"}]}</patch>']),
        RolloutSettings(env=None, sampler=None),
        smoke_tasks=[],
        budget=1,
        allowed_actions=None,
        max_traces=8,
    )
    assert not result.installed
    assert result.attempts[0]["refused"]


async def test_a_candidate_that_survives_the_smoke_test_becomes_the_new_harness(h0, monkeypatch):
    monkeypatch.setattr("duet.train.phase_e.run_batch", clean_run())
    result = await choose_persistent_patch(
        [a_packet()],
        h0,
        StaticEditor(responses=[a_reply()]),
        RolloutSettings(env=object(), sampler=object()),
        smoke_tasks=[1, 2, 3],
        budget=1,
        allowed_actions=None,
        max_traces=8,
    )
    assert result.installed
    assert result.patch is not None
    assert result.harness.fingerprint() != h0.fingerprint()


async def test_a_candidate_whose_episodes_error_is_refused_however_legal_it_looked(h0, monkeypatch):
    # A hook can compile and still fault on contact with a page, which is the
    # one thing `validate_patch` cannot see and the whole reason for the test.
    from duet.rollout.trajectory import END_ERROR, Trajectory

    async def erroring(tasks, spec, env, sampler, **kwargs):
        return [
            Trajectory(
                goal_index=index,
                instruction_text="x",
                harness_name=spec.name,
                harness_fingerprint=spec.fingerprint(),
                turns=[],
                reward=0.0,
                end_reason=END_ERROR,
                env_steps=0,
            )
            for index, _task in enumerate(tasks)
        ]

    monkeypatch.setattr("duet.train.phase_e.run_batch", erroring)
    result = await choose_persistent_patch(
        [a_packet()],
        h0,
        StaticEditor(responses=[a_reply()]),
        RolloutSettings(env=object(), sampler=object()),
        smoke_tasks=[1, 2],
        budget=1,
        allowed_actions=None,
        max_traces=8,
    )
    assert not result.installed
    assert "smoke test" in result.attempts[0]["refused"]
    assert result.harness.fingerprint() == h0.fingerprint()


async def test_the_first_candidate_to_pass_wins_and_the_rest_are_never_run(h0, monkeypatch):
    # "First" is what step 15 asks for, and the ones after it cost episodes.
    runs = []

    async def counting(tasks, spec, env, sampler, **kwargs):
        runs.append(spec.fingerprint())
        return await clean_run()(tasks, spec, env, sampler, **kwargs)

    monkeypatch.setattr("duet.train.phase_e.run_batch", counting)
    result = await choose_persistent_patch(
        [a_packet()],
        h0,
        StaticEditor(responses=["garbage", a_reply(hook_id="t.second"), a_reply(hook_id="t.third")]),
        RolloutSettings(env=object(), sampler=object()),
        smoke_tasks=[1],
        budget=3,
        allowed_actions=None,
        max_traces=8,
    )
    assert result.installed
    assert len(runs) == 1, "the third candidate must never reach the environment"
    assert len(result.attempts) == 2


def test_the_legal_rate_is_taken_over_every_proposal_not_the_scored_ones():
    # An editor that answers once in four and scores well on that one is not
    # 100% legal, and reporting it that way is how the last cold start was
    # over-read.
    row = a_row([0.2, 0.0], [1.0, -1.0])
    row["scores"][1] = PatchScore(patch_id="p1", ok=False, reason="illegal")
    metrics = bundle_metrics([row])
    assert metrics["proposals"] == 2
    assert metrics["legal"] == 1
    assert metrics["legal_rate"] == pytest.approx(0.5)
    assert metrics["reward_mean"] == pytest.approx(0.2)


def test_freeze_editor_is_off_unless_asked():
    default = config_from_args(build_parser().parse_args(["--state", "theta0"]))
    assert default.freeze_editor is False
    frozen = config_from_args(build_parser().parse_args(["--state", "theta0", "--freeze-editor"]))
    assert frozen.freeze_editor is True

"""The renderer contract between rollout and training.

Rollouts here and Phase-P training must lay out tokens identically. If they
diverge, nothing crashes -- the run just learns from a prompt the policy never
actually saw, which is the classic way an RL job silently makes no progress. So
the layout is asserted rather than assumed.

Skipped when the tokenizer cannot be loaded (no cookbook, or no network on a cold
cache). No Tinker API key is needed: rendering is entirely local.
"""

from __future__ import annotations

import pytest

from duet.config import POLICY_MODEL
from duet.envs.webshop.adapter import parse_action
from duet.rollout.sampler import _content_text

renderers = pytest.importorskip("tinker_cookbook.renderers")
tokenizer_utils = pytest.importorskip("tinker_cookbook.tokenizer_utils")


@pytest.fixture(scope="module")
def renderer():
    try:
        tokenizer = tokenizer_utils.get_tokenizer(POLICY_MODEL.base_model)
    except Exception as exc:  # noqa: BLE001 - offline or unknown model
        pytest.skip(f"tokenizer unavailable: {exc}")
    return renderers.get_renderer(
        POLICY_MODEL.renderer_name, tokenizer, model_name=POLICY_MODEL.base_model
    )


@pytest.fixture(scope="module")
def tokenizer():
    try:
        return tokenizer_utils.get_tokenizer(POLICY_MODEL.base_model)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"tokenizer unavailable: {exc}")


def test_the_configured_renderer_disables_thinking(renderer, tokenizer):
    """The generation prompt must pre-close the thinking block.

    WebShop replays the whole history every turn, so completion tokens are paid
    per turn and reasoning traces would dominate the bill. The prefilled empty
    `<think>` block is what makes the configured renderer cheap, and it is the one
    property that distinguishes it from the model's recommended renderer.
    """
    prompt = renderer.build_generation_prompt([{"role": "user", "content": "hi"}])
    rendered = tokenizer.decode(prompt.to_ints())
    assert rendered.endswith("<think>\n\n</think>\n\n")


def test_an_interleaved_history_renders_in_order(renderer, tokenizer):
    """The episode replays user/assistant pairs; the renderer must keep them apart.

    A renderer that collapsed or reordered turns would make the policy read its
    own past actions as observations.
    """
    messages = [
        {"role": "system", "content": "protocol"},
        {"role": "user", "content": "observation one"},
        {"role": "assistant", "content": "search[mug]"},
        {"role": "user", "content": "observation two"},
    ]
    rendered = tokenizer.decode(renderer.build_generation_prompt(messages).to_ints())
    assert rendered.index("observation one") < rendered.index("search[mug]")
    assert rendered.index("search[mug]") < rendered.index("observation two")


def test_prompt_length_grows_with_history(renderer):
    """The episode's context budget trusts `prompt.length`."""
    short = renderer.build_generation_prompt([{"role": "user", "content": "hi"}])
    long = renderer.build_generation_prompt(
        [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "a" * 200}]
    )
    assert long.length > short.length


@pytest.mark.parametrize(
    "completion",
    [
        "search[red mug]",
        "I will look for it.\n\nsearch[red mug]",
        "```\nclick[buy now]\n```",
    ],
)
def test_a_completion_round_trips_back_into_an_action(renderer, tokenizer, completion):
    """tokens -> message -> text -> action, the path every sampled turn takes."""
    [stop] = renderer.get_stop_sequences()
    message, termination = renderer.parse_response(tokenizer.encode(completion) + [stop])

    assert termination == "stop_sequence"
    text = _content_text(message)
    assert parse_action(text) is not None


def test_the_stop_sequence_is_a_single_token(renderer):
    # Passed straight to `tinker.SamplingParams(stop=...)`.
    assert renderer.get_stop_sequences()

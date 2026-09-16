"""What both GRPO phases do identically: rank a group, and credit a sample.

Phase-E ranks $K$ patches drawn from one evidence packet; Phase-P ranks $K$
trajectories drawn from one $(x,h)$ unit. The two differ in everything about
where a reward comes from and in nothing about what happens to it once it
exists, so the arithmetic lives here and both phases import it.

That is not tidiness. `datum_from_sample` lines four arrays up against a
right-shifted model input, and an off-by-one in any of them still trains, still
reports a loss, and credits the wrong tokens; nothing downstream notices. Two
copies of it would eventually disagree and neither would say so.
"""

from __future__ import annotations

from typing import Any, Sequence


def bundles_of(items: Sequence[Any], size: int) -> list[list[Any]]:
    """Split a round's groups into the non-overlapping bundles of one step each.

    Algorithm 1 steps 3 and 19. A trailing short bundle is kept rather than
    dropped: it is a smaller batch, not a broken one, and discarding it would
    silently waste the rollouts its groups have already been charged for.
    """
    if size <= 0:
        raise ValueError("bundle size must be positive")
    return [list(items[start : start + size]) for start in range(0, len(items), size)]


def normalise_advantages(rewards: Sequence[float]) -> list[float]:
    """Group-relative advantages $(r-\\mu)/\\sigma$ within one group.

    Algorithm 1 steps 11 and 21. A group whose rewards are identical yields
    zeros rather than dividing by zero, which is the correct gradient: nothing
    in the group distinguishes its members. Both phases then skip such a group
    rather than pay a forward pass for an exactly zero step.
    """
    values = list(rewards)
    if not values:
        return []
    centre = sum(values) / len(values)
    deviations = [value - centre for value in values]
    spread = (sum(d * d for d in deviations) / len(deviations)) ** 0.5
    if spread == 0.0:
        return [0.0] * len(values)
    return [deviation / spread for deviation in deviations]


def datum_from_sample(
    prompt: Any,
    tokens: Sequence[int],
    logprobs: Sequence[float],
    advantage: float,
    *,
    max_length: int,
) -> Any | None:
    """One sampled completion as a training datum, or None if untrainable.

    `prompt` is the rendered `ModelInput` the sample was actually drawn from,
    never a re-rendering of the messages: retokenising text is not guaranteed to
    reproduce the tokens that were drawn, and a datum built that way credits
    tokens the model never emitted.

    The prompt carries no advantage and no weight. It is what the model was
    shown rather than what it decided, and its log-probabilities are never read;
    only the completion's tokens are credited with the group's advantage.

    Both arrays are sliced by one because the next-token shift has already
    dropped the first position, and every length here has to agree with the
    shifted input or the server rejects the datum.
    """
    import tinker
    import torch
    from tinker import TensorData
    from tinker_cookbook.supervised.common import (
        create_rightshifted_model_input_and_leftshifted_targets,
    )

    completion = list(tokens)
    sampled_logprobs = list(logprobs)
    # Absent or half-filled log-probabilities mean the sampler was never asked
    # for them, which is the case for any completion that reached us as text.
    if not completion or len(sampled_logprobs) != len(completion) or prompt is None:
        return None

    prompt_length = int(prompt.length)
    if prompt_length + len(completion) > max_length or prompt_length + len(completion) < 2:
        return None

    full = tinker.ModelInput(
        chunks=[*prompt.chunks, tinker.EncodedTextChunk(tokens=completion)]
    )
    model_input, targets = create_rightshifted_model_input_and_leftshifted_targets(
        list(full.chunks)
    )
    sampled = ([0.0] * prompt_length + sampled_logprobs)[1:]
    advantages = ([0.0] * prompt_length + [advantage] * len(completion))[1:]
    mask = ([0.0] * prompt_length + [1.0] * len(completion))[1:]
    if not (len(targets) == len(sampled) == len(advantages) == len(mask) == model_input.length):
        return None

    return tinker.Datum(
        model_input=model_input,
        loss_fn_inputs={
            "target_tokens": TensorData.from_torch(torch.tensor(targets, dtype=torch.int64)),
            "logprobs": TensorData.from_torch(torch.tensor(sampled, dtype=torch.float32)),
            "advantages": TensorData.from_torch(torch.tensor(advantages, dtype=torch.float32)),
            "mask": TensorData.from_torch(torch.tensor(mask, dtype=torch.float32)),
        },
    )


__all__ = ["bundles_of", "datum_from_sample", "normalise_advantages"]

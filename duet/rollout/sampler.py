"""Samplers: what turns a `Decision` into an action string.

The episode is sampler-agnostic, so this module holds the implementations the
project needs. `ScriptedSampler` exists so the whole episode path -- hooks,
blocking, budgets, verifier -- can be tested end to end without a model, which is
what makes the harness runtime cheap to iterate on.

`TracingSampler` is the one Phase-P trains from. Everything else here only needs
the text of a decision; a policy gradient needs the tokens it was drawn as, and
those are visible only at the moment of sampling.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Protocol, Sequence

Message = dict[str, Any]


@dataclass
class Sampled:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0
    #: "stop" | "length"; a truncated action usually means a malformed one.
    stop_reason: str = "stop"


@dataclass
class TurnSample:
    """One policy decision as the sampler drew it, for policy-gradient training.

    `prompt` is the rendered `ModelInput` rather than the message list it came
    from. Training has to see the exact token layout that was sampled from, and
    re-rendering the messages afterwards is not guaranteed to reproduce it --
    which is the same reason `Proposal` keeps a prompt on the editor side.
    """

    prompt: Any = None
    tokens: list[int] = field(default_factory=list)
    logprobs: list[float] = field(default_factory=list)

    @property
    def trainable(self) -> bool:
        """Whether this turn carries what a policy-gradient step needs."""
        return bool(self.tokens) and len(self.logprobs) == len(self.tokens) and self.prompt is not None


#: The turn trace of the episode running in this task, or None when nobody is
#: recording. A context variable rather than an attribute because one sampler
#: serves many concurrent episodes: asyncio copies the context into every task it
#: creates, so each episode's `recording()` block collects only its own turns
#: while the sampler keeps one rate-limit gate and one usage counter for the
#: whole round.
_TRACE: contextvars.ContextVar[list[TurnSample] | None] = contextvars.ContextVar(
    "duet_turn_trace", default=None
)


class Sampler(Protocol):
    async def sample(self, messages: list[Message]) -> Sampled: ...


class ScriptedSampler:
    """Replays a fixed action list, then repeats its last action.

    Repeating rather than raising at the end of the script is intentional: it
    lets a test assert what the harness does when a policy gets stuck, which is
    the case most of the interesting hooks are written for.
    """

    def __init__(self, actions: Sequence[str], *, tokens_per_turn: int = 8) -> None:
        if not actions:
            raise ValueError("ScriptedSampler needs at least one action")
        self.actions = list(actions)
        self.tokens_per_turn = tokens_per_turn
        self.calls: list[list[Message]] = []

    async def sample(self, messages: list[Message]) -> Sampled:
        index = min(len(self.calls), len(self.actions) - 1)
        self.calls.append([dict(m) for m in messages])
        return Sampled(
            text=self.actions[index],
            prompt_tokens=sum(len(str(m.get("content", ""))) // 4 for m in messages),
            completion_tokens=self.tokens_per_turn,
        )


class CallbackSampler:
    """Chooses an action from the live prompt, for reactive scripted policies."""

    def __init__(self, decide: Callable[[list[Message]], str]) -> None:
        self._decide = decide
        self.turns = 0

    async def sample(self, messages: list[Message]) -> Sampled:
        self.turns += 1
        return Sampled(text=self._decide(messages), completion_tokens=8)


class TinkerSampler:
    """Samples from a Tinker sampling client.

    Renders chat messages to tokens with the cookbook renderer, so the exact same
    token layout is used for rollouts here and for training later -- a mismatch
    between the two is the classic way an RL run silently learns nothing.

    A semaphore bounds in-flight requests: the service rate-limits, and an
    unbounded rollout fan-out turns that into failed episodes rather than
    backpressure.
    """

    def __init__(
        self,
        sampling_client: Any,
        renderer: Any,
        *,
        max_tokens: int = 256,
        temperature: float = 1.0,
        max_concurrency: int = 32,
        seed: int | None = None,
        gate: asyncio.Semaphore | None = None,
    ) -> None:
        self.client = sampling_client
        self.renderer = renderer
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.seed = seed
        # A caller that builds several samplers against one endpoint passes a
        # shared gate, so the bound stays a bound on the endpoint rather than one
        # per sampler.
        self._gate = gate if gate is not None else asyncio.Semaphore(max_concurrency)
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.total_cached_prompt_tokens = 0
        self.requests = 0

    def count_tokens(self, messages: list[Message]) -> int:
        """Prompt length in tokens, for the episode's context budget."""
        return self.renderer.build_generation_prompt(messages).length

    def _record(self, sample: TurnSample) -> None:
        """Hand a drawn turn to whoever is recording. A no-op unless overridden."""

    async def sample(self, messages: list[Message]) -> Sampled:
        import tinker

        prompt = self.renderer.build_generation_prompt(messages)
        params = tinker.SamplingParams(
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            stop=self.renderer.get_stop_sequences(),
            seed=self.seed,
        )
        loop = asyncio.get_running_loop()
        started = loop.time()
        async with self._gate:
            response = await self.client.sample_async(
                prompt=prompt, num_samples=1, sampling_params=params
            )
        elapsed = loop.time() - started

        sequence = response.sequences[0]
        tokens = list(sequence.tokens)
        message, _termination = self.renderer.parse_response(tokens)
        text = _content_text(message)

        logprobs = sequence.logprobs
        self._record(
            TurnSample(
                prompt=prompt,
                tokens=tokens,
                # Kept aligned with `tokens` or left empty, never half-filled, so
                # `trainable` is one honest check rather than a length comparison
                # at every call site.
                logprobs=list(logprobs) if logprobs is not None else [],
            )
        )

        prompt_tokens = prompt.length
        self.requests += 1
        self.total_prompt_tokens += prompt_tokens
        self.total_completion_tokens += len(tokens)
        self.total_cached_prompt_tokens += int(getattr(response, "prompt_cache_hit_tokens", 0) or 0)
        return Sampled(
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=len(tokens),
            seconds=elapsed,
            stop_reason=str(getattr(sequence, "stop_reason", "stop")),
        )

    def usage(self) -> dict[str, Any]:
        return {
            "requests": self.requests,
            "prompt_tokens": self.total_prompt_tokens,
            "cached_prompt_tokens": self.total_cached_prompt_tokens,
            "completion_tokens": self.total_completion_tokens,
        }


class TracingSampler(TinkerSampler):
    """A `TinkerSampler` that keeps the token-level trace of each episode.

    This exists so Phase-P can reuse `run_episode` rather than reimplement it.
    A policy gradient needs the prompt, tokens and log-probabilities of every
    decision, and none of those survive the `Sampled` that the episode loop
    consumes -- so instead of inlining sampling into a second copy of the episode
    loop, the sampler records what the loop throws away.

    One instance serves a whole bundle of concurrent episodes. `recording()`
    scopes a trace to the task that opens it, which is what makes the turns of
    sixteen interleaved episodes land in sixteen separate lists.
    """

    @contextlib.contextmanager
    def recording(self) -> Iterator[list[TurnSample]]:
        """Collect the turns drawn inside this block, in the order they were drawn.

        Must be opened inside the task that runs the episode. Opening it around
        an `asyncio.gather` would give every episode in the gather the same list,
        and the turns of one episode would train as though they were another's.
        """
        turns: list[TurnSample] = []
        token = _TRACE.set(turns)
        try:
            yield turns
        finally:
            _TRACE.reset(token)

    def _record(self, sample: TurnSample) -> None:
        turns = _TRACE.get()
        if turns is not None:
            turns.append(sample)


def _content_text(message: Any) -> str:
    """Flatten a renderer message into plain text.

    Renderers return either a string or a list of typed content parts depending
    on the model family, and thinking parts must be dropped: only the visible
    reply can carry an action.
    """
    content = message.get("content") if isinstance(message, dict) else getattr(message, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        pieces = []
        for part in content:
            kind = part.get("type") if isinstance(part, dict) else getattr(part, "type", None)
            if kind in (None, "text"):
                text = part.get("text") if isinstance(part, dict) else getattr(part, "text", "")
                if text:
                    pieces.append(str(text))
        return "\n".join(pieces)
    return str(content or "")

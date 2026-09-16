"""Sampling patches from an editor model.

Three implementations behind one protocol. `OpenAICompatEditor` talks to any
OpenAI-compatible chat endpoint, which covers the teacher used for the probe and
cold-start data (DashScope's compatible mode by default). `TinkerEditor` samples
from a Tinker checkpoint, which is what the editor becomes once it is trained --
section 4.1 initialises it from the same base model as the policy. `StaticEditor`
replays fixed responses so the parser and the probe can be tested without a
network.

Having the trained editor satisfy the same protocol as the teacher is what lets
`probe.py` measure both with one code path, and the teacher's numbers become the
bar the trained editor has to clear.

The parser is deliberately forgiving about everything except the patch itself. A
model that wraps its JSON in a markdown fence, narrates before the opening tag or
forgets the closing one has still communicated a patch, and refusing those would
measure the model's formatting rather than its editing. What is *not* repaired is
the patch's content: malformed JSON, a missing `actions` list or an unknown action
type all reach `validate_patch` and score zero, because those are exactly the
failures Phase-E needs to see in the reward.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol, Sequence

from duet.config import EDITOR_MODEL, load_dotenv
from duet.harness.patch import Patch, PatchError

DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DEFAULT_MODEL = "qwen3.8-max"
DEFAULT_TIMEOUT_S = 300.0
DEFAULT_MAX_RETRIES = 3

#: Sent with every request, and the single most important line in this file.
#:
#: The prompt already asks the editor to reason inside `<think>`, so a model with
#: its own hidden reasoning channel does the work twice -- and the hidden half is
#: not bounded by `max_tokens`. On the real 8.7k-token packet prompt, qwen3.8-max
#: with server-side thinking on emitted 28k characters of reasoning and *zero*
#: characters of answer inside 150 seconds, and a non-streaming request simply
#: never returned. With it off the same prompt answers in about 10 seconds.
#:
#: Turning it off also puts the reasoning where it is needed: inside `<think>` in
#: the response body, which is what the cold-start SFT demonstrations are made of.
#: Hidden reasoning would be unavailable to imitate.
DEFAULT_EXTRA_BODY: dict[str, Any] = {"enable_thinking": False}

#: Worth another attempt: rate limits and server faults. A 400 or a 401 will fail
#: identically however many times it is sent, and retrying only delays the error.
_RETRYABLE_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504})

_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
_PATCH_RE = re.compile(r"<patch>(.*?)(?:</patch>|$)", re.DOTALL | re.IGNORECASE)
_PATCH_OPEN_RE = re.compile(r"<patch>", re.IGNORECASE)
_TAG_RE = re.compile(r"</?(?:think|patch)>", re.IGNORECASE)
_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.MULTILINE)


@dataclass
class Proposal:
    """One editor sample: what it thought, what it emitted, what parsed out."""

    index: int
    raw: str
    think: str = ""
    patch: Patch | None = None
    parse_error: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0
    #: The endpoint stopped at `max_tokens` rather than at the end of the reply.
    truncated: bool = False
    #: The sampled completion as tokens, with the sampler's log-probability for
    #: each, and the prompt they continue. Phase-E needs all three to turn a
    #: reward into a gradient, and none of them survive a round trip through
    #: text: retokenising the reply is not guaranteed to reproduce the tokens
    #: that were actually drawn. Only `TinkerEditor` fills these -- a teacher
    #: behind a chat endpoint is a different model, so its tokens would be
    #: meaningless to train on, and `phase_e.py` refuses one for that reason.
    tokens: list[int] = field(default_factory=list)
    logprobs: list[float] = field(default_factory=list)
    prompt: Any = None

    @property
    def parsed(self) -> bool:
        return self.patch is not None

    @property
    def trainable(self) -> bool:
        """Whether this sample carries what a policy-gradient step needs."""
        return bool(self.tokens) and len(self.logprobs) == len(self.tokens) and self.prompt is not None

    def to_dict(self, *, include_raw: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "index": self.index,
            "parsed": self.parsed,
            "parse_error": self.parse_error,
            "truncated": self.truncated,
            "think": self.think,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "seconds": round(self.seconds, 2),
        }
        if self.patch is not None:
            payload["patch_id"] = self.patch.patch_id
            payload["patch"] = self.patch.to_dict()
        if include_raw:
            payload["raw"] = self.raw
        return payload


class EditorClient(Protocol):
    async def propose(
        self, messages: Sequence[dict[str, str]], *, k: int
    ) -> list[Proposal]: ...


def strip_fences(text: str) -> str:
    return _FENCE_RE.sub("", text).strip()


def extract_json_object(text: str) -> str:
    """The first balanced `{...}` in a string, ignoring braces inside strings.

    Needed because hook code is a JSON string containing Python, and Python is
    full of braces. A naive rfind("}") would cut the object at the wrong place
    the moment a hook returns a dict literal, which every hook does.
    """
    start = text.find("{")
    if start < 0:
        raise ValueError("no JSON object found")
    depth = 0
    in_string = False
    escaped = False
    for position in range(start, len(text)):
        char = text[position]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start : position + 1]
    raise ValueError("JSON object is not closed")


def normalise_prefilled(raw: str) -> str:
    """Give a `prefill_think_patch` reply back the tags it did not write.

    Under that protocol the chat template opens `<think>`, so the reply starts
    mid-block and only closes it. Restoring the tag lets one parser read both
    that and a teacher endpoint's self-opened reply, which is what keeps the
    cold-start demonstrations and the trained editor on one code path.

    A reply that writes neither tag needs `<patch>` read as the boundary
    instead. Asking for the closing tag is not enough to get it: a teacher told
    to reason in four bullets writes four bullets and goes straight to the
    patch, having taken the fourth for the end of the thought. Without this the
    reasoning is not merely unmarked but invisible, and a demonstration built
    from the parsed halves carries an empty thinking block.
    """
    text = raw or ""
    if not text.strip():
        return text
    head = text.lstrip()
    if head.lower().startswith("<think"):
        return text
    if "</think>" in head.lower():
        return f"<think>{text}"
    patch = _PATCH_OPEN_RE.search(text)
    # Nothing before the patch is a bare patch, not an unmarked thought.
    if patch is None or not text[: patch.start()].strip():
        return text
    return f"<think>{text[: patch.start()].rstrip()}</think>\n{text[patch.start() :]}"


def parse_response(raw: str, *, index: int = 0, patch_id: str = "") -> Proposal:
    """Pull `<think>` and `<patch>` out of one editor completion."""
    raw = normalise_prefilled(raw)
    proposal = Proposal(index=index, raw=raw)
    think = _THINK_RE.search(raw or "")
    proposal.think = think.group(1).strip() if think else ""

    block = _PATCH_RE.search(raw or "")
    # Some models drop the tags entirely and answer with the bare object. That is
    # still an unambiguous patch, so it is accepted rather than scored as a
    # formatting failure that tells Phase-E nothing about editing ability.
    body = block.group(1) if block else (raw or "")
    if not block and think:
        body = (raw or "")[think.end() :]

    try:
        payload = extract_json_object(strip_fences(body))
    except ValueError as exc:
        proposal.parse_error = f"no patch JSON in the response: {exc}"
        return proposal

    try:
        proposal.patch = Patch.from_json(payload, patch_id=patch_id)
    except PatchError as exc:
        proposal.parse_error = str(exc)
    return proposal


def proposal_from_reply(body: Mapping[str, Any], *, index: int, max_tokens: int) -> Proposal:
    """Read one `/chat/completions` reply into a proposal.

    Separate from the request so the awkward shapes -- a reply cut off at the
    limit, reasoning arriving beside the content instead of inside `<think>` --
    can be exercised without an endpoint.

    A truncated reply is called truncated. It reaches the parser as a patch that
    will not parse, which is also what a model that cannot follow the format
    produces, and the two want opposite fixes: a bigger budget, or a better
    prompt. Left undistinguished, the first is counted as the second and the
    probe reports a formatting problem it does not have.
    """
    choice = (body.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    usage = body.get("usage") or {}

    proposal = parse_response(_completion_text(message), index=index)
    proposal.prompt_tokens = int(usage.get("prompt_tokens") or 0)
    proposal.completion_tokens = int(usage.get("completion_tokens") or 0)
    # Some endpoints put chain-of-thought in a separate field rather than in
    # <think>; keep it so the cold-start demonstrations have their reasoning.
    if not proposal.think and message.get("reasoning_content"):
        proposal.think = str(message["reasoning_content"]).strip()

    if choice.get("finish_reason") == "length":
        proposal.truncated = True
        if proposal.patch is None:
            proposal.parse_error = f"reply hit max_tokens={max_tokens} before the patch closed"
    return proposal


def demonstration_response(proposal: Proposal) -> str | None:
    """The assistant turn of one cold-start demonstration, or None if unusable.

    Refusing a proposal with no reasoning is the point. Emitting `<think></think>`
    instead costs nothing at write time and teaches the editor to skip straight
    to the patch, which is what happened to the first 133 demonstrations: they
    scored well, trained cleanly, and produced a model that never reasons.

    The reasoning is otherwise kept as the teacher wrote it. Its bullets are the
    shape the prompt asks for, so flattening them here would train the editor
    against its own instructions.
    """
    if proposal.patch is None:
        return None
    reasoning = _TAG_RE.sub(" ", proposal.think or "")
    reasoning = re.sub(r"\n{3,}", "\n\n", reasoning).strip()
    if not reasoning:
        return None
    return f"<think>{reasoning}</think>\n<patch>{proposal.patch.to_json(indent=None)}</patch>"


class EditorRequestError(RuntimeError):
    """The endpoint refused the request in a way retrying will not fix."""


@dataclass
class EditorConfig:
    """Where the editor lives. Endpoint, key and model are environment-driven."""

    base_url: str = ""
    api_key: str = ""
    model: str = ""
    temperature: float = 1.0
    #: Five times the longest reply seen over 200 teacher proposals (1,623
    #: tokens, p99 1,418). A ceiling only costs what is generated beneath it, so
    #: the headroom is free; a reply cut short is a proposal paid for and thrown
    #: away, and on a six-hour run it is noticed hours after the fact.
    max_tokens: int = 8192
    timeout_s: float = DEFAULT_TIMEOUT_S
    max_retries: int = DEFAULT_MAX_RETRIES
    max_concurrency: int = 4
    #: Merged into the request body; see DEFAULT_EXTRA_BODY.
    extra_body: dict[str, Any] = field(default_factory=lambda: dict(DEFAULT_EXTRA_BODY))

    @classmethod
    def from_env(cls, **overrides: Any) -> EditorConfig:
        """Read `DUET_EDITOR_*` from the environment and `.env`.

        The key is never accepted as an argument or written to a report; it only
        ever exists in the process environment.
        """
        load_dotenv()
        config = cls(
            base_url=os.environ.get("DUET_EDITOR_BASE_URL") or DEFAULT_BASE_URL,
            api_key=os.environ.get("DUET_EDITOR_API_KEY", ""),
            model=os.environ.get("DUET_EDITOR_MODEL") or DEFAULT_MODEL,
        )
        for key, value in overrides.items():
            if value is not None:
                setattr(config, key, value)
        return config

    def require_key(self) -> None:
        if not self.api_key:
            raise SystemExit(
                "DUET_EDITOR_API_KEY is not set. Add it to .env at the repo root, "
                "alongside DUET_EDITOR_BASE_URL and DUET_EDITOR_MODEL."
            )

    @property
    def name(self) -> str:
        return self.model

    def describe(self) -> str:
        return f"{self.model} at {self.base_url}"

    def to_dict(self) -> dict[str, Any]:
        """Serialisable form. Deliberately omits the key."""
        return {
            "base_url": self.base_url,
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "max_concurrency": self.max_concurrency,
            "extra_body": dict(self.extra_body),
        }


class OpenAICompatEditor:
    """An editor behind any OpenAI-compatible `/chat/completions` endpoint."""

    def __init__(self, config: EditorConfig | None = None) -> None:
        self.config = config or EditorConfig.from_env()
        self.config.require_key()
        self._gate = asyncio.Semaphore(self.config.max_concurrency)
        self.requests = 0
        self.failures = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0

    async def propose(self, messages: Sequence[dict[str, str]], *, k: int) -> list[Proposal]:
        """Sample `k` patches from one packet.

        Sampled one request at a time rather than with `n=k`: not every
        compatible endpoint honours `n`, and the ones that do often return `k`
        near-identical completions from a single forward pass, which would give
        the GRPO group nothing to rank.
        """
        results = await asyncio.gather(
            *(self._one(messages, index) for index in range(k)), return_exceptions=True
        )
        proposals: list[Proposal] = []
        for index, result in enumerate(results):
            if isinstance(result, BaseException):
                self.failures += 1
                proposals.append(
                    Proposal(index=index, raw="", parse_error=f"editor request failed: {result}")
                )
            else:
                proposals.append(result)
        return proposals

    async def _one(self, messages: Sequence[dict[str, str]], index: int) -> Proposal:
        import httpx

        payload = {
            "model": self.config.model,
            "messages": list(messages),
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
            **self.config.extra_body,
        }
        headers = {
            "Authorization": f"Bearer {self.config.api_key}",
            "Content-Type": "application/json",
        }
        url = self.config.base_url.rstrip("/") + "/chat/completions"

        loop = asyncio.get_running_loop()
        started = loop.time()
        async with self._gate:
            body = await self._post(url, payload, headers)

        self.requests += 1
        proposal = proposal_from_reply(body, index=index, max_tokens=self.config.max_tokens)
        self.prompt_tokens += proposal.prompt_tokens
        self.completion_tokens += proposal.completion_tokens
        proposal.seconds = loop.time() - started
        return proposal

    async def _post(self, url: str, payload: dict[str, Any], headers: dict[str, str]) -> dict[str, Any]:
        """POST with backoff on the failures that a retry can actually fix."""
        import httpx

        for attempt in range(self.config.max_retries):
            last = attempt == self.config.max_retries - 1
            try:
                async with httpx.AsyncClient(timeout=self.config.timeout_s) as client:
                    response = await client.post(url, json=payload, headers=headers)
            except httpx.HTTPError as exc:
                if last:
                    raise EditorRequestError(f"{type(exc).__name__}: {exc}") from exc
                await asyncio.sleep(2.0**attempt)
                continue

            if response.status_code == 200:
                return response.json()
            detail = f"HTTP {response.status_code}: {response.text[:300]}"
            if response.status_code not in _RETRYABLE_STATUS or last:
                raise EditorRequestError(detail)
            # Rate limits are the common case, and retrying at once just burns
            # the next slot too.
            await asyncio.sleep(2.0**attempt)
        raise EditorRequestError("exhausted retries")  # pragma: no cover

    def usage(self) -> dict[str, Any]:
        return {
            "requests": self.requests,
            "failures": self.failures,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
        }


def _completion_text(message: dict[str, Any]) -> str:
    """Flatten a parsed reply back into the text the editor actually wrote.

    The Qwen renderers treat `</think>` as the end of the model's native
    reasoning channel, so they split a reply at that tag into a `thinking` part
    and a `text` part. This prompt asks for `<think>` inside the reply body, so
    both halves are the answer: keeping only `text` silently discards the
    reasoning that the cold-start demonstrations are made of.
    """
    content = message.get("content")
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return str(content or "")

    pieces: list[str] = []
    for part in content:
        if not isinstance(part, dict):
            continue
        if part.get("type") == "thinking":
            thinking = str(part.get("thinking") or "").strip()
            if not thinking:
                continue
            # The split consumed the tags it matched on, so restore them: the
            # patch parser looks for a closed <think> block.
            if not thinking.startswith("<think>"):
                thinking = f"<think>{thinking}"
            if not thinking.endswith("</think>"):
                thinking = f"{thinking}</think>"
            pieces.append(thinking)
        else:
            pieces.append(str(part.get("text") or ""))
    return "\n".join(piece for piece in pieces if piece)


@dataclass
class TinkerEditorConfig:
    """A trained editor: which checkpoint, and how it is sampled."""

    model_path: str = ""
    base_model: str = EDITOR_MODEL.base_model
    #: Must match the renderer the checkpoint was trained under. A mismatch
    #: changes the token layout between training and sampling, and the model
    #: quietly stops producing what it was fitted to produce.
    renderer_name: str = EDITOR_MODEL.renderer_name
    temperature: float = 1.0
    max_tokens: int = 4096
    max_concurrency: int = 4
    seed: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend": "tinker",
            "model_path": self.model_path,
            "base_model": self.base_model,
            "renderer": self.renderer_name,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "max_concurrency": self.max_concurrency,
        }

    @property
    def name(self) -> str:
        return self.base_model if not self.model_path else f"{self.base_model} (trained)"

    def describe(self) -> str:
        return f"{self.base_model} from {self.model_path or 'base weights, untrained'}"


class TinkerEditor:
    """An editor sampled from a Tinker checkpoint.

    Unlike `OpenAICompatEditor`, this asks for all $K$ patches in one request.
    That is safe here for the reason it was not there: `num_samples` on a Tinker
    sampling client draws independent sequences at the configured temperature,
    rather than the near-duplicate completions some chat endpoints return for
    `n=k`, so the GRPO group still has something to rank.
    """

    def __init__(self, sampling_client: Any, renderer: Any, config: TinkerEditorConfig) -> None:
        self.client = sampling_client
        self.renderer = renderer
        self.config = config
        self._gate = asyncio.Semaphore(max(1, config.max_concurrency))
        self.requests = 0
        self.failures = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0

    @classmethod
    async def create(cls, config: TinkerEditorConfig) -> TinkerEditor:
        from duet.config import load_dotenv

        load_dotenv()
        if not os.environ.get("TINKER_API_KEY"):
            raise SystemExit("TINKER_API_KEY is not set. Export it, or add it to .env at the repo root.")
        import tinker
        from tinker_cookbook import renderers, tokenizer_utils

        service = tinker.ServiceClient()
        tokenizer = tokenizer_utils.get_tokenizer(config.base_model)
        renderer = renderers.get_renderer(
            config.renderer_name, tokenizer, model_name=config.base_model
        )
        client = await service.create_sampling_client_async(
            model_path=config.model_path or None,
            base_model=None if config.model_path else config.base_model,
        )
        return cls(client, renderer, config)

    async def propose(self, messages: Sequence[dict[str, str]], *, k: int) -> list[Proposal]:
        import tinker

        prompt = self.renderer.build_generation_prompt(list(messages))
        params = tinker.SamplingParams(
            max_tokens=self.config.max_tokens,
            temperature=self.config.temperature,
            stop=self.renderer.get_stop_sequences(),
            seed=self.config.seed,
        )
        loop = asyncio.get_running_loop()
        started = loop.time()
        try:
            async with self._gate:
                response = await self.client.sample_async(
                    prompt=prompt, num_samples=k, sampling_params=params
                )
        except Exception as exc:  # noqa: BLE001 - one packet's failure is scored, not raised
            self.failures += k
            return [
                Proposal(index=index, raw="", parse_error=f"editor request failed: {exc}")
                for index in range(k)
            ]

        elapsed = loop.time() - started
        self.requests += 1
        self.prompt_tokens += prompt.length

        proposals: list[Proposal] = []
        for index, sequence in enumerate(response.sequences):
            tokens = list(sequence.tokens)
            message, _termination = self.renderer.parse_response(tokens)
            proposal = parse_response(_completion_text(message), index=index)
            proposal.prompt_tokens = prompt.length
            proposal.completion_tokens = len(tokens)
            proposal.seconds = elapsed
            proposal.tokens = tokens
            # Absent when the sampler was not asked for them; kept aligned with
            # `tokens` or left empty, never half-filled, so `trainable` is one
            # honest check rather than a length comparison at every call site.
            logprobs = sequence.logprobs
            proposal.logprobs = list(logprobs) if logprobs is not None else []
            proposal.prompt = prompt
            proposals.append(proposal)
            self.completion_tokens += len(tokens)
        return proposals

    def usage(self) -> dict[str, Any]:
        return {
            "requests": self.requests,
            "failures": self.failures,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
        }


@dataclass
class StaticEditor:
    """Replays fixed completions, for tests and for replaying a saved probe."""

    responses: list[str] = field(default_factory=list)
    calls: list[list[dict[str, str]]] = field(default_factory=list)

    async def propose(self, messages: Sequence[dict[str, str]], *, k: int) -> list[Proposal]:
        self.calls.append([dict(m) for m in messages])
        start = (len(self.calls) - 1) * k
        return [
            parse_response(self.responses[(start + index) % len(self.responses)], index=index)
            for index in range(k)
        ]

    def usage(self) -> dict[str, Any]:
        return {"requests": len(self.calls), "failures": 0}


__all__ = [
    "DEFAULT_BASE_URL",
    "DEFAULT_EXTRA_BODY",
    "DEFAULT_MODEL",
    "EditorClient",
    "EditorConfig",
    "EditorRequestError",
    "OpenAICompatEditor",
    "Proposal",
    "StaticEditor",
    "TinkerEditor",
    "TinkerEditorConfig",
    "demonstration_response",
    "extract_json_object",
    "normalise_prefilled",
    "parse_response",
    "proposal_from_reply",
    "strip_fences",
]

"""A policy sampler behind any OpenAI-compatible `/v1/chat/completions` endpoint.

Local eval talks to vLLM (or any compatible server) through this, so the episode
loop never learns that Tinker is gone. The request asks the Qwen3.5 chat template
to pre-close an empty `<think>` block -- the same property
`qwen3_5_disable_thinking` enforces on the Tinker side. Without that, every
WebShop turn would spend its 256-token budget on reasoning and the action would
often not arrive at all.
"""

from __future__ import annotations

import asyncio
import os
import re
from pathlib import Path
from typing import Any

import httpx

from duet.rollout.sampler import Sampled, _content_text

Message = dict[str, Any]

DEFAULT_BASE_URL = "http://127.0.0.1:8100/v1"
DEFAULT_MODEL = "policy"
DEFAULT_TIMEOUT_S = 120.0
DEFAULT_MAX_RETRIES = 4
_RETRYABLE_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504})

#: Matches Tinker's `qwen3_5_disable_thinking` + `SamplingParams` defaults
#: (`temperature=1`, `top_k=-1`, `top_p=1`, stop on `<|im_end|>`). The empty
#: think block is already on the prompt, so the model continues from the
#: visible reply. A multi-turn WebShop history renders to the same tokens
#: as the cookbook renderer when `enable_thinking=false`.
DEFAULT_EXTRA_BODY: dict[str, Any] = {
    "enable_thinking": False,
    "chat_template_kwargs": {"enable_thinking": False},
    "top_p": 1.0,
    "top_k": -1,
    "stop": ["<|im_end|>"],
}

_THINK_BLOCK = re.compile(r"<think>.*?</think>\s*", re.DOTALL | re.IGNORECASE)


class SamplerRequestError(RuntimeError):
    """The endpoint refused the request in a way retrying will not fix."""


def visible_action(text: str) -> str:
    """Drop a leftover think block. The action is whatever remains.

    Some servers honour `enable_thinking=false` by prefilling the tags and still
    echoing them in `content`. The episode parses the raw string as a WebShop
    action, so those tags have to come off here rather than become
    `search[<think>...]`.
    """
    stripped = _THINK_BLOCK.sub("", text).strip()
    return stripped or text.strip()


class OpenAICompatSampler:
    """Samples actions from `/v1/chat/completions`."""

    def __init__(
        self,
        *,
        base_url: str = DEFAULT_BASE_URL,
        model: str = DEFAULT_MODEL,
        api_key: str = "",
        temperature: float = 1.0,
        max_tokens: int = 256,
        max_concurrency: int = 8,
        seed: int | None = None,
        extra_body: dict[str, Any] | None = None,
        tokenizer_path: str | Path | None = None,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        max_retries: int = DEFAULT_MAX_RETRIES,
        transport: Any = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key or os.environ.get("DUET_LOCAL_API_KEY") or "local"
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.seed = seed
        self.extra_body = dict(DEFAULT_EXTRA_BODY if extra_body is None else extra_body)
        self.tokenizer_path = Path(tokenizer_path) if tokenizer_path else None
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self._gate = asyncio.Semaphore(max_concurrency)
        self._transport = transport
        self._tokenizer: Any = None
        self._tokenizer_failed = False
        self.requests = 0
        self.failures = 0
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.total_cached_prompt_tokens = 0

    def count_tokens(self, messages: list[Message]) -> int:
        """Prompt length for the episode's context budget.

        Prefers the local HF tokenizer with the same `enable_thinking=false`
        template the request uses. A missing tokenizer falls back to a character
        estimate so a smoke run still has *a* budget rather than none.
        """
        tokenizer = self._load_tokenizer()
        if tokenizer is not None:
            encoded = tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            # Qwen3.5's tokenizer returns a BatchEncoding; `len()` is then
            # the number of keys (2), not the prompt length.
            ids = encoded["input_ids"] if hasattr(encoded, "keys") and "input_ids" in encoded else encoded
            if ids and isinstance(ids[0], (list, tuple)):
                ids = ids[0]
            return len(ids)
        return max(1, sum(len(str(item.get("content", ""))) for item in messages) // 4)

    def _load_tokenizer(self) -> Any:
        if self._tokenizer is not None or self._tokenizer_failed:
            return self._tokenizer
        path = self.tokenizer_path
        if path is None or not (path / "tokenizer.json").exists():
            self._tokenizer_failed = True
            return None
        try:
            from transformers import AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(str(path), trust_remote_code=True)
        except Exception:  # noqa: BLE001 - eval can run without an exact count
            self._tokenizer_failed = True
            return None
        return self._tokenizer

    async def sample(self, messages: list[Message]) -> Sampled:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": list(messages),
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            **self.extra_body,
        }
        if self.seed is not None:
            payload["seed"] = self.seed

        loop = asyncio.get_running_loop()
        started = loop.time()
        async with self._gate:
            body = await self._post(payload)
        elapsed = loop.time() - started

        choice = (body.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        text = visible_action(_content_text(message))
        usage = body.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        # vLLM 0.19 sends `"prompt_tokens_details": null`. `.get(key, {})`
        # only substitutes when the key is missing, so a present null
        # would otherwise blow up on `.get("cached_tokens")`.
        details = usage.get("prompt_tokens_details") or {}
        cached = int(details.get("cached_tokens") or usage.get("cached_tokens") or 0)
        finish = str(choice.get("finish_reason") or "stop")
        self.requests += 1
        self.total_prompt_tokens += prompt_tokens
        self.total_completion_tokens += completion_tokens
        self.total_cached_prompt_tokens += cached
        return Sampled(
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            seconds=elapsed,
            stop_reason="length" if finish == "length" else "stop",
        )

    async def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        url = self.base_url + "/chat/completions"
        last_error: Exception | None = None
        for attempt in range(self.max_retries):
            last = attempt == self.max_retries - 1
            try:
                async with httpx.AsyncClient(
                    timeout=self.timeout_s, transport=self._transport
                ) as client:
                    response = await client.post(url, json=payload, headers=headers)
            except httpx.HTTPError as exc:
                last_error = SamplerRequestError(f"{type(exc).__name__}: {exc}")
                if last:
                    self.failures += 1
                    raise last_error from exc
                await asyncio.sleep(2.0**attempt)
                continue
            if response.status_code == 200:
                return response.json()
            detail = f"HTTP {response.status_code}: {response.text[:300]}"
            last_error = SamplerRequestError(detail)
            if response.status_code not in _RETRYABLE_STATUS or last:
                self.failures += 1
                raise last_error
            await asyncio.sleep(2.0**attempt)
        self.failures += 1
        raise last_error or SamplerRequestError("exhausted retries")

    def usage(self) -> dict[str, Any]:
        return {
            "requests": self.requests,
            "failures": self.failures,
            "prompt_tokens": self.total_prompt_tokens,
            "cached_prompt_tokens": self.total_cached_prompt_tokens,
            "completion_tokens": self.total_completion_tokens,
        }


async def discover_model(base_url: str, *, transport: Any = None) -> str:
    """The first id advertised by `GET /v1/models`, or `policy` if the call fails."""
    url = base_url.rstrip("/") + "/models"
    try:
        async with httpx.AsyncClient(timeout=10.0, transport=transport) as client:
            response = await client.get(url)
            response.raise_for_status()
            rows = (response.json() or {}).get("data") or []
    except (httpx.HTTPError, ValueError):
        return DEFAULT_MODEL
    if not rows:
        return DEFAULT_MODEL
    return str(rows[0].get("id") or DEFAULT_MODEL)


async def wait_for_server(base_url: str, *, timeout_s: float = 600.0) -> None:
    """Block until `/models` answers. vLLM can take minutes to load a 9B."""
    url = base_url.rstrip("/") + "/models"
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout_s
    last = "not yet contacted"
    while loop.time() < deadline:
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                response = await client.get(url)
            if response.status_code == 200:
                return
            last = f"HTTP {response.status_code}"
        except httpx.HTTPError as exc:
            last = f"{type(exc).__name__}: {exc}"
        await asyncio.sleep(2.0)
    raise SamplerRequestError(f"local server at {base_url} did not become ready: {last}")

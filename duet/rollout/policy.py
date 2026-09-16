"""Building the frozen policy $\\pi_{\\phi_0}$ that every measurement shares.

Phase-E's paired rerun, the noise calibration that sizes its batches, and the
evaluation it is compared against all sample from the same policy. Constructing
it in three places is how a renderer, a temperature or a context ceiling silently
drifts between the baseline a patch is measured against and the rerun it is
measured with -- and a $\\Delta_B$ measured across such a drift is not a patch
effect at all. So it is built once, here.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from typing import Any, Callable

from duet.config import POLICY_MODEL, load_dotenv
from duet.rollout.openai_sampler import DEFAULT_BASE_URL

Message = dict[str, Any]


@dataclass(frozen=True)
class PolicyConfig:
    """Everything that changes what the frozen policy emits.

    `seed` defaults to None deliberately. A fixed seed is what you want for a
    reproducible evaluation, and exactly what you must not have when measuring
    rerun variance, since it would report the sampler's noise as zero.
    """

    base_model: str = POLICY_MODEL.base_model
    model_path: str | None = None
    renderer_name: str = POLICY_MODEL.renderer_name
    temperature: float = POLICY_MODEL.temperature
    max_tokens: int = POLICY_MODEL.max_tokens_per_turn
    max_context_tokens: int = POLICY_MODEL.max_context_tokens
    seed: int | None = None
    #: `tinker` is what the finished WebShop/ALFWorld runs used. `openai` talks
    #: to a local vLLM (or any `/v1/chat/completions`) and is how a GPU
    #: collection avoids Tinker token rates.
    backend: str = "tinker"
    base_url: str = DEFAULT_BASE_URL
    served_model: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


async def build_tinker_sampler(
    config: PolicyConfig,
    *,
    max_concurrency: int = 32,
) -> tuple[Any, Callable[[list[Message]], int]]:
    """Return (sampler, token_counter) for the Tinker-hosted policy."""
    from duet.rollout.sampler import TinkerSampler

    load_dotenv()
    if not os.environ.get("TINKER_API_KEY"):
        raise SystemExit(
            "TINKER_API_KEY is not set. Export it, or add it to .env at the repo root."
        )
    import tinker
    from tinker_cookbook import renderers, tokenizer_utils

    service = tinker.ServiceClient()
    tokenizer = tokenizer_utils.get_tokenizer(config.base_model)
    renderer = renderers.get_renderer(config.renderer_name, tokenizer, model_name=config.base_model)
    client = await service.create_sampling_client_async(
        model_path=config.model_path or None,
        base_model=None if config.model_path else config.base_model,
    )
    sampler = TinkerSampler(
        client,
        renderer,
        max_tokens=config.max_tokens,
        temperature=config.temperature,
        max_concurrency=max_concurrency,
        seed=config.seed,
    )
    return sampler, sampler.count_tokens


async def build_openai_sampler(
    config: PolicyConfig,
    *,
    max_concurrency: int = 32,
) -> tuple[Any, Callable[[list[Message]], int]]:
    """Return (sampler, token_counter) for a local OpenAI-compatible server."""
    from pathlib import Path

    from duet.rollout.openai_sampler import (
        OpenAICompatSampler,
        discover_model,
        wait_for_server,
    )

    await wait_for_server(config.base_url)
    model = config.served_model or await discover_model(config.base_url)
    tokenizer_path = None
    candidate = Path(config.base_model)
    if (candidate / "tokenizer.json").exists():
        tokenizer_path = candidate
    sampler = OpenAICompatSampler(
        base_url=config.base_url,
        model=model,
        temperature=config.temperature,
        max_tokens=config.max_tokens,
        max_concurrency=max_concurrency,
        seed=config.seed,
        tokenizer_path=tokenizer_path,
    )
    return sampler, sampler.count_tokens


async def build_policy_sampler(
    config: PolicyConfig,
    *,
    max_concurrency: int = 32,
) -> tuple[Any, Callable[[list[Message]], int]]:
    """The one constructor every measurement path should call."""
    if config.backend == "openai":
        return await build_openai_sampler(config, max_concurrency=max_concurrency)
    if config.backend == "tinker":
        return await build_tinker_sampler(config, max_concurrency=max_concurrency)
    raise ValueError(f"unknown policy backend {config.backend!r}")


def add_policy_arguments(parser: Any) -> None:
    """Attach the flags that define a `PolicyConfig` to an argument parser."""
    parser.add_argument("--base-model", default=POLICY_MODEL.base_model)
    parser.add_argument("--model-path", default=None, help="a Tinker checkpoint, instead of the base model")
    parser.add_argument("--renderer", default=POLICY_MODEL.renderer_name)
    parser.add_argument("--temperature", type=float, default=POLICY_MODEL.temperature)
    parser.add_argument("--max-tokens", type=int, default=POLICY_MODEL.max_tokens_per_turn)
    parser.add_argument("--max-context-tokens", type=int, default=POLICY_MODEL.max_context_tokens)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--policy-backend",
        choices=("tinker", "openai"),
        default="tinker",
        help="tinker (default) or a local OpenAI-compatible server (vLLM)",
    )
    parser.add_argument(
        "--policy-base-url",
        default=DEFAULT_BASE_URL,
        help="for --policy-backend openai; the /v1 endpoint. "
        "collect accepts a comma-separated list and pins one replica per leg",
    )
    parser.add_argument(
        "--policy-model",
        default="",
        help="served model id; omitted means the first id advertised by /v1/models",
    )


def policy_config_from_args(args: Any) -> PolicyConfig:
    return PolicyConfig(
        base_model=args.base_model,
        model_path=args.model_path,
        renderer_name=args.renderer,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        max_context_tokens=args.max_context_tokens,
        seed=args.seed,
        backend=getattr(args, "policy_backend", "tinker"),
        base_url=getattr(args, "policy_base_url", DEFAULT_BASE_URL),
        served_model=getattr(args, "policy_model", "") or "",
    )


__all__ = [
    "PolicyConfig",
    "add_policy_arguments",
    "build_openai_sampler",
    "build_policy_sampler",
    "build_tinker_sampler",
    "policy_config_from_args",
]

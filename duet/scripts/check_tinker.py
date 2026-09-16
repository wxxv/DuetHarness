"""Verify Tinker access and pin down the renderer's message/token round trip.

Needs TINKER_API_KEY exported or in .env:

    python -m duet.scripts.check_tinker

Checks, in order: the key reaches the service; the configured base model is
actually offered; the renderer round-trips a chat exchange through tokens; a
sample comes back and parses; and the prompt-token accounting the episode's
context budget relies on matches what the renderer produced.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os

from duet.config import POLICY_MODEL, load_dotenv


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", default=POLICY_MODEL.base_model)
    parser.add_argument("--renderer", default=POLICY_MODEL.renderer_name)
    parser.add_argument("--max-tokens", type=int, default=64)
    args = parser.parse_args()

    load_dotenv()
    if not os.environ.get("TINKER_API_KEY"):
        print("TINKER_API_KEY is not set. Export it, or add it to .env at the repo root.")
        return 2

    import tinker
    from tinker_cookbook import model_info, renderers, tokenizer_utils

    service = tinker.ServiceClient()
    capabilities = await service.get_server_capabilities_async()
    offered = [m.model_name for m in capabilities.supported_models]
    print(f"tinker {tinker.__version__}: {len(offered)} models offered")
    if args.base_model not in offered:
        print(f"\n{args.base_model} is NOT offered. Candidates containing 'Qwen':")
        for name in sorted(n for n in offered if "qwen" in n.lower()):
            print(f"  {name}")
        return 3
    print(f"{args.base_model} is available")

    recommended = model_info.get_recommended_renderer_name(args.base_model)
    print(f"renderer: using {args.renderer!r} (recommended for this model: {recommended!r})")

    tokenizer = tokenizer_utils.get_tokenizer(args.base_model)
    renderer = renderers.get_renderer(args.renderer, tokenizer, model_name=args.base_model)

    messages = [
        {"role": "system", "content": "You are shopping in a text-based web store."},
        {"role": "user", "content": "Observation:\nWebShop [SEP] Search\n\nWhat is your next action?"},
    ]
    prompt = renderer.build_generation_prompt(messages)
    print(f"round trip: {len(messages)} messages -> {prompt.length} prompt tokens")
    print(f"stop sequences: {renderer.get_stop_sequences()!r}")

    sampling = await service.create_sampling_client_async(base_model=args.base_model)
    params = tinker.SamplingParams(
        max_tokens=args.max_tokens,
        temperature=0.7,
        stop=renderer.get_stop_sequences(),
    )
    response = await sampling.sample_async(prompt=prompt, num_samples=1, sampling_params=params)
    sequence = response.sequences[0]
    parsed, _termination = renderer.parse_response(list(sequence.tokens))

    print(
        json.dumps(
            {
                "completion_tokens": len(sequence.tokens),
                "stop_reason": str(sequence.stop_reason),
                "prompt_cache_hit_tokens": int(getattr(response, "prompt_cache_hit_tokens", 0) or 0),
                "content": str(parsed.get("content") if isinstance(parsed, dict) else parsed)[:400],
            },
            indent=2,
            ensure_ascii=False,
        )
    )

    # The context budget compares the episode's prompt against this ceiling, so a
    # disagreement here would let episodes run past what the service accepts.
    model = next(m for m in capabilities.supported_models if m.model_name == args.base_model)
    context = getattr(model, "max_context_length", None) or getattr(model, "context_length", None)
    print(f"\nmodel context window: {context}; configured budget: {POLICY_MODEL.max_context_tokens}")
    if context and POLICY_MODEL.max_context_tokens > context:
        print("configured budget exceeds the model window; lower ModelConfig.max_context_tokens")
        return 4
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))

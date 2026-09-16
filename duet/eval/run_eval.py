"""Measure $J(\\phi, h)$ for one policy and one harness on one split.

With no `--harness` this is the Default baseline $J(\\phi_0, h_0)$. Needs the
env service already up:

    python -m duet.eval.run_eval --split dev --limit 200 --concurrency 16

Writes trajectories and the report under runs/, and prints a go/no-go read on
whether the baseline leaves room for a patch to show a measurable gain.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from duet.config import (
    RUNS_ROOT,
    TINKER_PRICE_CACHED_PROMPT_PER_MTOK,
    TINKER_PRICE_COMPLETION_PER_MTOK,
    TINKER_PRICE_PROMPT_PER_MTOK,
)
from duet.envs.registry import add_benchmark_argument, get_benchmark
from duet.eval.heuristic import naive_shopper
from duet.eval.report import TokenPrices, format_report, go_no_go, scale_projection, summarise
from duet.phase_e.score import load_harness
from duet.rollout.driver import run_batch
from duet.rollout.policy import add_policy_arguments, build_tinker_sampler, policy_config_from_args
from duet.rollout.sampler import ScriptedSampler


async def _build_sampler(args) -> tuple[object, object | None]:
    """Returns (sampler, token_counter)."""
    if args.sampler == "heuristic":
        # A free non-LLM floor, and a check on the measurement chain.
        return naive_shopper(), None
    if args.sampler == "scripted":
        # A policy that cannot shop at all, for the pipeline's degenerate case.
        return ScriptedSampler(["search[table]", "click[buy now]"]), None

    return await build_tinker_sampler(
        policy_config_from_args(args), max_concurrency=args.concurrency
    )


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_benchmark_argument(parser)
    parser.add_argument("--split", default="dev")
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--harness", default="h0", help="'h0', 'empty', or a path to a harness JSON")
    parser.add_argument("--sampler", choices=("tinker", "heuristic", "scripted"), default="tinker")
    add_policy_arguments(parser)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--label", default="")
    parser.add_argument("--out", default=None, help="run directory; defaults to a timestamp under runs/")
    parser.add_argument(
        "--price-prompt",
        type=float,
        default=TINKER_PRICE_PROMPT_PER_MTOK,
        help="USD per million prompt tokens; defaults to the policy model's list price",
    )
    parser.add_argument(
        "--price-cached-prompt", type=float, default=TINKER_PRICE_CACHED_PROMPT_PER_MTOK
    )
    parser.add_argument("--price-completion", type=float, default=TINKER_PRICE_COMPLETION_PER_MTOK)
    args = parser.parse_args()

    bench = get_benchmark(args.benchmark)
    bench.check_split(args.split)
    spec = load_harness(args.harness, args.benchmark)
    tasks = bench.load_split(args.split)[args.offset : args.offset + args.limit]
    if not tasks:
        print(f"no tasks in {args.split}[{args.offset}:{args.offset + args.limit}]")
        return 2

    # Before the run directory, so a missing credential does not litter runs/.
    sampler, token_counter = await _build_sampler(args)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    out_dir = Path(args.out) if args.out else RUNS_ROOT / f"eval-{args.split}-{spec.name}-{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)

    policy = "phi0" if args.sampler == "tinker" else args.sampler
    label = args.label or f"J({policy}, {spec.name}) on {args.split}[{args.offset}:{args.offset + len(tasks)}]"
    print(f"{label}\n  harness {spec.name} ({spec.fingerprint()}), {len(spec.hooks)} hooks")
    print(f"  params {spec.params}")
    print(f"  writing to {out_dir}\n")

    done = 0
    started = time.perf_counter()

    def progress(trajectory) -> None:
        nonlocal done
        done += 1
        if done % 10 == 0 or done == len(tasks):
            elapsed = time.perf_counter() - started
            print(
                f"  {done}/{len(tasks)} episodes  {elapsed:.0f}s  "
                f"({elapsed / done:.1f}s/episode)",
                flush=True,
            )

    async with bench.open_client() as env:
        health = await env.health()
        print(f"  env service: {json.dumps(health)}\n")
        trajectories = await run_batch(
            tasks,
            spec,
            env,
            sampler,  # type: ignore[arg-type]
            concurrency=args.concurrency,
            token_counter=token_counter,  # type: ignore[arg-type]
            max_context_tokens=args.max_context_tokens,
            on_finish=progress,
        )
    wall = time.perf_counter() - started

    usage = sampler.usage() if hasattr(sampler, "usage") else {}
    prices = TokenPrices(
        prompt_per_mtok=args.price_prompt,
        cached_prompt_per_mtok=args.price_cached_prompt,
        completion_per_mtok=args.price_completion,
    )
    report = summarise(trajectories, wall_seconds=wall, usage=usage, prices=prices, label=label)
    verdict = go_no_go(report)
    report["verdict"] = verdict
    report["projection"] = scale_projection(report, episodes=(1_000, 10_000, 100_000))
    report["config"] = {
        "benchmark": bench.name,
        "split": args.split,
        "offset": args.offset,
        "limit": len(tasks),
        "sampler": args.sampler,
        "base_model": args.base_model,
        "model_path": args.model_path,
        "renderer": args.renderer,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "max_context_tokens": args.max_context_tokens,
        "concurrency": args.concurrency,
        "seed": args.seed,
    }

    (out_dir / "harness.json").write_text(spec.to_json())
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    with (out_dir / "trajectories.jsonl").open("w") as handle:
        for trajectory in trajectories:
            handle.write(json.dumps(trajectory.to_dict(), ensure_ascii=False) + "\n")

    print("\n" + format_report(report, verdict))
    print("\nprojected cost at scale (per phase, at this per-episode rate)")
    for row in report["projection"]:
        print(f"  {row['episodes']:>7,} episodes  {row['hours']:>8.2f} h  ${row['usd']:>9.2f}")
    print(f"\nwrote {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))

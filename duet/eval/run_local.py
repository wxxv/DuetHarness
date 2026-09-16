"""Evaluate a locally exported checkpoint against a local OpenAI-compatible server.

This is not `run_test`. §3.4's one-shot closed test still goes through Tinker
and writes under `runs/<name>/test/`. This entry point is the offline path:
load the exported policy + harness, talk to a vLLM (or compatible) server, and
write a separate report under `runs/`.

Needs the env service already up, and a server holding the weights:

    # GPU env -- default GPU 3, the card that is usually free here
    python -m duet.scripts.serve_local_policy --checkpoint checkpoints/duet_main/BEST

    # duet env
    python -m duet.scripts.serve_webshop --slots 32
    python -m duet.eval.run_local --checkpoint checkpoints/duet_main/BEST --split dev --limit 200

`--print-bundle` stops after resolving the checkpoint, so a missing adapter is
visible before the env service is started.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from duet.config import POLICY_MODEL, RUNS_ROOT
from duet.envs.registry import add_benchmark_argument, get_benchmark
from duet.eval.local_checkpoint import CheckpointError, LocalBundle, resolve_local_checkpoint
from duet.eval.report import TokenPrices, format_report, go_no_go, summarise
from duet.phase_e.score import load_harness
from duet.rollout.driver import run_batch
from duet.rollout.openai_sampler import (
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    OpenAICompatSampler,
    discover_model,
    wait_for_server,
)


def load_bundle_harness(bundle: LocalBundle, benchmark: str):
    """The harness the checkpoint froze, checked against the fingerprint it recorded."""
    spec = load_harness(bundle.harness_source, benchmark)
    recorded = bundle.recorded_fingerprint
    if recorded and spec.fingerprint() != recorded:
        raise CheckpointError(
            f"{bundle.harness_source} now hashes to {spec.fingerprint()}, but "
            f"{bundle.tag} was exported as {recorded}. The harness file has changed "
            f"since the export, or --harness pointed at the wrong spec."
        )
    return spec


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    add_benchmark_argument(parser)
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="exported dir: C*_r*, a run's BEST, an SFT dump, or a raw HF tree",
    )
    parser.add_argument("--split", default="dev")
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--harness", default=None, help="override the checkpoint's harness")
    parser.add_argument(
        "--base-model",
        default=None,
        help="override the HF directory used for token counting (and recorded in the report)",
    )
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument(
        "--model",
        default="",
        help="served model id; omitted means the first id advertised by /v1/models",
    )
    parser.add_argument("--temperature", type=float, default=POLICY_MODEL.temperature)
    parser.add_argument("--max-tokens", type=int, default=POLICY_MODEL.max_tokens_per_turn)
    parser.add_argument(
        "--max-context-tokens", type=int, default=POLICY_MODEL.max_context_tokens
    )
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--label", default="")
    parser.add_argument("--out", default=None)
    parser.add_argument(
        "--wait-s",
        type=float,
        default=600.0,
        help="seconds to wait for /v1/models before sampling",
    )
    parser.add_argument(
        "--print-bundle",
        action="store_true",
        help="resolve the checkpoint and exit, without contacting the server",
    )
    return parser


async def run_local(args: argparse.Namespace) -> int:
    try:
        bundle = resolve_local_checkpoint(
            args.checkpoint, base_model=args.base_model, harness=args.harness
        )
    except CheckpointError as exc:
        print(f"refused: {exc}")
        return 2

    if args.print_bundle:
        print(json.dumps(bundle.to_dict(), indent=2, ensure_ascii=False))
        return 0

    bench = get_benchmark(args.benchmark)
    bench.check_split(args.split)
    try:
        spec = load_bundle_harness(bundle, bench.name)
    except (CheckpointError, ValueError) as exc:
        print(f"refused: {exc}")
        return 2

    tasks = bench.load_split(args.split)[args.offset : args.offset + args.limit]
    if not tasks:
        print(f"no tasks in {args.split}[{args.offset}:{args.offset + args.limit}]")
        return 2

    try:
        await wait_for_server(args.base_url, timeout_s=args.wait_s)
    except Exception as exc:  # noqa: BLE001 - turned into an exit, not a stack
        print(f"refused: {exc}")
        return 2

    model = args.model or await discover_model(args.base_url)
    sampler = OpenAICompatSampler(
        base_url=args.base_url,
        model=model,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        max_concurrency=args.concurrency,
        seed=args.seed,
        tokenizer_path=_tokenizer_dir(bundle),
    )

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    out_dir = (
        Path(args.out)
        if args.out
        else RUNS_ROOT / f"local-{args.split}-{bundle.tag}-{stamp}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    label = args.label or (
        f"local J({bundle.tag}, {spec.name}) on "
        f"{args.split}[{args.offset}:{args.offset + len(tasks)}]"
    )
    print(f"{label}")
    print(f"  checkpoint {bundle.checkpoint_dir}")
    print(f"  policy     {bundle.merged_model or bundle.policy_adapter or bundle.base_model}")
    print(f"  harness    {spec.name} ({spec.fingerprint()}), {len(spec.hooks)} hooks")
    print(f"  server     {args.base_url}  model={model}")
    print(f"  writing to {out_dir}\n")

    done = 0
    started = time.perf_counter()

    def progress(_trajectory) -> None:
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
            sampler,
            concurrency=args.concurrency,
            token_counter=sampler.count_tokens,
            max_context_tokens=args.max_context_tokens,
            on_finish=progress,
        )
    wall = time.perf_counter() - started

    # Local serving has no list price. Zero keeps the cost block in the report
    # without pretending Tinker rates still apply.
    report = summarise(
        trajectories,
        wall_seconds=wall,
        usage=sampler.usage(),
        prices=TokenPrices(prompt_per_mtok=0.0, cached_prompt_per_mtok=0.0, completion_per_mtok=0.0),
        label=label,
    )
    report["verdict"] = go_no_go(report)
    report["backend"] = "local"
    report["checkpoint"] = bundle.to_dict()
    report["config"] = {
        "benchmark": bench.name,
        "split": args.split,
        "offset": args.offset,
        "limit": len(tasks),
        "sampler": "openai",
        "base_url": args.base_url,
        "model": model,
        "base_model": bundle.base_model,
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

    print("\n" + format_report(report, report["verdict"]))
    print(f"\nwrote {out_dir}")
    return 0


def _tokenizer_dir(bundle: LocalBundle) -> Path | None:
    """Prefer the local 9B tokenizer; a HF id is not a directory."""
    for candidate in (bundle.merged_model, Path(bundle.base_model)):
        if candidate is not None and (Path(candidate) / "tokenizer.json").exists():
            return Path(candidate)
    return None


async def main() -> int:
    return await run_local(build_parser().parse_args())


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))

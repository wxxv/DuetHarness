"""§3.4: the one test run, on the checkpoint that validation already chose.

    python -m duet.eval.run_test --run runs/duet_main

$J_{\\mathrm{test}}(\\phi^{(n^*)},h^{(n^*)})$ over $\\mathcal T_{\\mathrm{test}}$,
with the effort columns §4.1 pre-registers alongside it.

What makes this a separate entry point from `run_eval` is not the arithmetic --
that is the same `summarise` -- but the discipline around it. §4.1 allows test to
run once, on one checkpoint, chosen by validation alone. Three things here exist
only to hold that:

$n^*$ is read out of the run's own report. There is no flag for choosing a
different index, because the realistic way test leaks into selection is not
fraud: it is reading the validation curve, disagreeing with it, and testing the
checkpoint you preferred. `run_eval` can evaluate any pair on any split and is
the honest place to do that; it just does not get to be called a test result.

Decoding settings are inherited from the run rather than defaulted. §4.1 requires
every method to test under identical decoding, and a temperature retyped by hand
is how one row of a table stops being comparable with the rest of it.

A second run is refused, and forcing one is recorded in the artefact. The
protocol cannot be enforced against someone determined to peek, but it can be
made to leave a mark rather than living in that person's memory. `--limit`
truncates the split for smoke checks and writes under `test-smoke/` instead, so
checking that the plumbing works cannot cost a run the test it gets.

The editor is never constructed here and no patch is generated or installed, so
$h^{(n^*)}$ is fixed across all test tasks. That is asserted rather than claimed:
every trajectory reports the harness it ran under, and those fingerprints have to
agree with each other and with the checkpoint's.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from duet.config import (
    TINKER_PRICE_CACHED_PROMPT_PER_MTOK,
    TINKER_PRICE_COMPLETION_PER_MTOK,
    TINKER_PRICE_PROMPT_PER_MTOK,
    claim_output_dir,
    load_dotenv,
)
from duet.envs.registry import DEFAULT_BENCHMARK, get_benchmark
from duet.eval.report import TokenPrices, format_report, summarise
from duet.phase_e.score import load_harness
from duet.rollout.driver import run_batch
from duet.rollout.policy import PolicyConfig, build_tinker_sampler


class ProtocolError(RuntimeError):
    """The run cannot be tested without breaking §3.4 or §4.1."""


def resolve_checkpoint(run_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Read $C_{n^*}$ out of a finished loop run. Returns (loop report, checkpoint).

    A run still in progress is refused. Its $n^*$ is the best of the checkpoints
    written *so far*, which is not the quantity §3.4 tests: later rounds can still
    beat it, and testing the leader at some arbitrary interruption turns test into
    a function of when the run happened to be looked at.
    """
    report_path = run_dir / "report.json"
    if not report_path.exists():
        raise ProtocolError(
            f"{report_path} does not exist. Only a finished run has an n*; "
            f"let `duet.train.loop` reach its early stop or its round budget first."
        )
    report = json.loads(report_path.read_text())

    state_path = run_dir / "state.json"
    if state_path.exists():
        state = json.loads(state_path.read_text())
        # `report.json` is written when the loop returns, `state.json` after every
        # stage. State ahead of the report means the loop ran on afterwards and
        # this report is stale -- its n* may not be the run's n*.
        if int(state.get("n") or 0) != int(report.get("N") or 0):
            raise ProtocolError(
                f"{run_dir} has advanced past its report (state n={state.get('n')}, "
                f"report N={report.get('N')}). Rerun `duet.train.loop` so it writes a "
                f"current report, then test that."
            )

    checkpoint = report.get("best_checkpoint")
    if not checkpoint:
        raise ProtocolError(f"{report_path} names no best_checkpoint")
    if checkpoint.get("j_val") is None:
        raise ProtocolError(
            f"C_{checkpoint.get('n')} was never evaluated on validation, so it cannot be "
            f"the checkpoint validation chose"
        )
    return report, checkpoint


def policy_from_run(loop_report: dict[str, Any], checkpoint: dict[str, Any]) -> PolicyConfig:
    """The checkpoint's policy, decoded exactly as the run's validation decoded it.

    Sampling stays unseeded, matching how $J_{\\mathrm{val}}$ and the Default
    baseline were measured; §4.1 asks for identical decoding across methods, not
    for a fixed sampling seed.
    """
    config = loop_report.get("config") or {}
    missing = [
        key
        for key in ("base_model", "renderer_name", "temperature", "max_tokens", "max_context_tokens")
        if key not in config
    ]
    if missing:
        raise ProtocolError(f"the run's config does not record {', '.join(missing)}")
    return PolicyConfig(
        base_model=config["base_model"],
        model_path=checkpoint.get("policy_model_path"),
        renderer_name=config["renderer_name"],
        temperature=float(config["temperature"]),
        max_tokens=int(config["max_tokens"]),
        max_context_tokens=int(config["max_context_tokens"]),
        seed=None,
    )


def benchmark_from_run(loop_report: dict[str, Any]) -> str:
    """The benchmark the run trained on, inherited rather than passed in.

    A closed test that could be pointed at a different benchmark than the one
    that produced the checkpoint would report a number for a policy that never
    trained on those tasks. Runs recorded before `--benchmark` existed carry no
    such key and are WebShop by construction.
    """
    return str((loop_report.get("config") or {}).get("benchmark") or DEFAULT_BENCHMARK)


def check_harness_held(trajectories, expected_fingerprint: str) -> str:
    """§3.4's "$h^{(n^*)}$ is held fixed on every test task", checked against the episodes.

    Every episode records the harness it ran under, so a patch installed mid-test
    or a checkpoint whose recorded fingerprint does not match the file it points
    at both show up here rather than in the numbers.
    """
    seen = sorted({t.harness_fingerprint for t in trajectories})
    if len(seen) != 1:
        raise ProtocolError(f"the harness changed during the test run: saw {seen}")
    if seen[0] != expected_fingerprint:
        raise ProtocolError(
            f"episodes ran under harness {seen[0]}, but C_n* records {expected_fingerprint}"
        )
    return seen[0]


def selection_block(loop_report: dict[str, Any], checkpoint: dict[str, Any]) -> dict[str, Any]:
    """What the run's own history contributes to §4.2's main-table row.

    $J^{\\mathrm{val}}(C_{n^*})$ against $J^{\\mathrm{val}}(C_N)$ is the
    pre-registered read on late-training regression, and §4.2 keeps it on
    validation precisely because there is no test number for the last round.
    """
    trajectory = loop_report.get("trajectory") or []
    last = trajectory[-1] if trajectory else {}
    return {
        "n_star": checkpoint.get("n"),
        "N": loop_report.get("N"),
        "t_stop": loop_report.get("t_stop"),
        "stop_reason": loop_report.get("stop_reason"),
        "j_val_at_n_star": checkpoint.get("j_val"),
        "j_val_at_N": last.get("j_val"),
        "round_of_n_star": checkpoint.get("round"),
        "phase_of_n_star": checkpoint.get("phase"),
        "training_episodes": (loop_report.get("cost") or {}).get("episodes"),
        "training_usd": (loop_report.get("cost") or {}).get("usd"),
        "harness_pool_size": len(loop_report.get("pool") or []),
    }


async def run_test(
    run_dir: Path,
    *,
    split: str = "test",
    limit: int | None = None,
    concurrency: int = 16,
    again: bool = False,
) -> dict[str, Any]:
    load_dotenv()
    loop_report, checkpoint = resolve_checkpoint(run_dir)

    # A truncated run is not the test run, so it neither occupies the one-shot slot
    # nor is blocked by it. Otherwise a smoke check on a real run would silently
    # spend that run's only test, and the way to recover would be `--again`.
    full = limit is None
    out_dir = run_dir / ("test" if full else "test-smoke")
    previous = out_dir / "report.json"
    attempt = 1
    if previous.exists():
        earlier = json.loads(previous.read_text())
        attempt = int(earlier.get("attempt") or 1) + 1
        if full and not again:
            raise ProtocolError(
                f"{previous} already exists: this run has been tested "
                f"(J_test={((earlier.get('score') or {}).get('shaped_mean'))}). §4.1 allows one "
                f"test run per run. Pass --again to add another, which will be recorded as "
                f"attempt {attempt} in the report."
            )

    bench = get_benchmark(benchmark_from_run(loop_report))
    spec = load_harness(checkpoint["harness_path"], bench.name)
    recorded = checkpoint.get("harness_fingerprint")
    if recorded and spec.fingerprint() != recorded:
        raise ProtocolError(
            f"{checkpoint['harness_path']} now hashes to {spec.fingerprint()}, but C_"
            f"{checkpoint.get('n')} was selected as {recorded}. The harness file has changed "
            f"since validation measured it."
        )

    bench.check_split(split)
    tasks = bench.load_split(split)
    if limit is not None:
        tasks = tasks[:limit]
    if not tasks:
        raise ProtocolError(f"no tasks in {split}")

    policy = policy_from_run(loop_report, checkpoint)
    sampler, token_counter = await build_tinker_sampler(policy, max_concurrency=concurrency)

    out_dir.mkdir(parents=True, exist_ok=True)
    lock = claim_output_dir(out_dir)  # noqa: F841 - the lock lives as long as this handle

    print(f"J_test for {run_dir}")
    print(f"  C_{checkpoint['n']} from round {checkpoint['round']} phase {checkpoint['phase']}")
    print(f"  policy  {checkpoint.get('policy_model_path') or 'base weights'}")
    print(f"  harness {spec.name} ({spec.fingerprint()}), {len(spec.hooks)} hooks")
    print(f"  chosen on validation at J_val={checkpoint['j_val']:.4f}")
    print(f"  {bench.name} {len(tasks)} tasks from {split}, decoding inherited from the run")
    if not full:
        print(
            f"  SMOKE: {split} truncated to {len(tasks)} of {len(bench.load_split(split))}; this is not "
            f"a test result and does not use up the run's one test"
        )
    if full and attempt > 1:
        print(f"  WARNING: attempt {attempt}; §4.1 allows one test run per run")
    print()

    done = 0
    started = time.perf_counter()

    def progress(_trajectory) -> None:
        nonlocal done
        done += 1
        if done % 25 == 0 or done == len(tasks):
            elapsed = time.perf_counter() - started
            print(
                f"  {done}/{len(tasks)} episodes  {elapsed:.0f}s "
                f"({elapsed / done:.1f}s/episode)",
                flush=True,
            )

    async with bench.open_client() as env:
        await env.health()
        trajectories = await run_batch(
            list(tasks),
            spec,
            env,
            sampler,
            concurrency=concurrency,
            token_counter=token_counter,
            max_context_tokens=policy.max_context_tokens,
            on_finish=progress,
        )
    wall = time.perf_counter() - started

    report = summarise(
        trajectories,
        wall_seconds=wall,
        usage=sampler.usage(),
        prices=TokenPrices(
            prompt_per_mtok=TINKER_PRICE_PROMPT_PER_MTOK,
            cached_prompt_per_mtok=TINKER_PRICE_CACHED_PROMPT_PER_MTOK,
            completion_per_mtok=TINKER_PRICE_COMPLETION_PER_MTOK,
        ),
        label=f"J_test(C_{checkpoint['n']}) on {split}[0:{len(tasks)}]",
    )
    report["attempt"] = attempt
    report["run_dir"] = str(run_dir)
    report["benchmark"] = bench.name
    report["split"] = split
    #: False means the split was truncated, so this is a smoke check rather than
    #: $J_{\mathrm{test}}$ over $\mathcal T_{\mathrm{test}}$.
    report["full_split"] = full
    report["finished_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    report["checkpoint"] = checkpoint
    report["selection"] = selection_block(loop_report, checkpoint)
    report["policy"] = policy.to_dict()
    # No editor was constructed and no patch generated, so this is a statement
    # about what ran, verified against the episodes.
    report["protocol"] = {
        "editor_invoked": False,
        "patches_installed": 0,
        "harness_held_constant": check_harness_held(trajectories, spec.fingerprint()),
    }

    (out_dir / "harness.json").write_text(spec.to_json())
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    with (out_dir / "trajectories.jsonl").open("w") as handle:
        for trajectory in trajectories:
            handle.write(json.dumps(trajectory.to_dict(), ensure_ascii=False) + "\n")
    return report


def format_test(report: dict[str, Any]) -> str:
    """The §4.2 main-table row, plus the effort columns §4.1 asks for."""
    selection = report["selection"]
    score, effort, cost = report["score"], report["effort"], report["cost"]
    regression = (
        selection["j_val_at_N"] - selection["j_val_at_n_star"]
        if selection["j_val_at_n_star"] is not None and selection["j_val_at_N"] is not None
        else None
    )
    lines = [
        format_report(report),
        "",
        "selection (validation only)",
        f"  n*                     {selection['n_star']} "
        f"(round {selection['round_of_n_star']}, phase {selection['phase_of_n_star']})",
        f"  N                      {selection['N']}",
        f"  t_stop                 {selection['t_stop']} ({selection['stop_reason']})",
        f"  J_val(C_n*)            {selection['j_val_at_n_star']:.4f}",
        (
            f"  J_val(C_N)             {selection['j_val_at_N']:.4f}"
            if selection["j_val_at_N"] is not None
            else "  J_val(C_N)             -"
        ),
        (
            f"  late-round change      {regression:+.4f}"
            if regression is not None
            else "  late-round change      -"
        ),
        f"  harness pool           {selection['harness_pool_size']}",
        f"  training episodes      {selection['training_episodes']}",
        "",
        "test row",
        f"  J_test (shaped)        {score['shaped_mean']:.4f}",
        f"  success rate           {score['success_rate']:.4f}",
        f"  env steps / episode    {effort['env_steps_mean']:.2f}",
        # In WebShop the policy's action *is* the tool call, so a turn is one call.
        f"  tool calls / episode   {effort['turns_mean']:.2f}",
        f"  prompt tok / episode   {cost['prompt_tokens_per_episode']:.1f}",
        f"  complet. tok / episode {cost['completion_tokens_per_episode']:.1f}",
        f"  wall-clock             {cost['wall_seconds']:.0f}s "
        f"({cost['wall_seconds_per_episode']:.2f}s/episode)",
        f"  hook triggers          {report['harness_activity']['effects']}",
    ]
    if not report.get("full_split", True):
        lines += [
            "",
            f"  SMOKE: {report['episodes']} episodes of a truncated {report['split']}; "
            f"not a test result",
        ]
    elif report["attempt"] > 1:
        lines += ["", f"  attempt {report['attempt']}: §4.1 allows one test run per run"]
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, help="a finished `duet.train.loop` run directory")
    parser.add_argument("--split", default="test")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="truncate the split for a smoke check; writes to test-smoke/ and is not a test result",
    )
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument(
        "--again",
        action="store_true",
        help="test a run that has already been tested; recorded as a repeat attempt",
    )
    return parser


async def main() -> int:
    args = build_parser().parse_args()
    try:
        report = await run_test(
            Path(args.run),
            split=args.split,
            limit=args.limit,
            concurrency=args.concurrency,
            again=args.again,
        )
    except ProtocolError as exc:
        print(f"refused: {exc}")
        return 2
    print("\n" + format_test(report))
    print(f"\nwrote {Path(args.run) / 'test'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))

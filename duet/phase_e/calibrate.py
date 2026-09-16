"""How much of a measured $\\Delta_B$ is noise, and how large $|B|$ must be.

Phase-E scores a patch by $\\Delta_B = J_B(\\text{patched}) - J_B(\\text{baseline})$
over the same tasks. Pairing removes the between-task variance -- which on WebShop
is the dominant one, since the shaped score of a hard task and an easy task differ
far more than two attempts at the same task -- but it cannot remove the policy's
own sampling noise, because the two runs sample independently.

So the quantity that sets the batch size is the *within-task* variance
$\\sigma_w^2$: the spread of one task's reward across repeated attempts under the
same (policy, harness). Estimating it from many tasks repeated a few times each
is far tighter than reading the spread of a handful of $J_B$ values directly, and
it extrapolates to any $|B|$:

    Var(J_B)                     = sigma_w^2 / |B|
    Var(Delta_B), independent    = 2 sigma_w^2 / |B|
    Var(Delta_B), shared baseline =  sigma_w^2 / |B|

The last line is why Phase-E reuses one baseline rerun across the $K$ patches
sampled from a packet. It halves the variance of the comparison that actually
drives GRPO -- which ranks the $K$ patches against each other, so the shared
baseline term cancels -- on top of saving $K-1$ reruns.

    python -m duet.phase_e.calibrate --tasks 24 --repeats 4

Needs the env service up. Writes runs/calibration-<stamp>/report.json.
"""

from __future__ import annotations

import argparse
import asyncio
import itertools
import json
import math
import random
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, pstdev, variance
from typing import Any, Sequence

from duet.config import (
    RUNS_ROOT,
    TINKER_PRICE_CACHED_PROMPT_PER_MTOK,
    TINKER_PRICE_COMPLETION_PER_MTOK,
    TINKER_PRICE_PROMPT_PER_MTOK,
)
from duet.envs.registry import (
    DEFAULT_BENCHMARK,
    Task,
    add_benchmark_argument,
    get_benchmark,
)
from duet.eval.report import TokenPrices
from duet.harness.h0 import initial_harness
from duet.harness.spec import HarnessSpec
from duet.rollout.driver import run_batch
from duet.rollout.policy import (
    PolicyConfig,
    add_policy_arguments,
    build_policy_sampler,
    policy_config_from_args,
)
from duet.rollout.trajectory import Trajectory

#: Batch sizes the report sizes up. Phase-E pays 2|B| episodes per patch, so the
#: useful range is bounded from above by cost, not by statistics.
CANDIDATE_BATCH_SIZES: tuple[int, ...] = (8, 16, 24, 32, 48, 64, 96)

#: The gain a patch should be able to demonstrate. Harness-R1 reports about +9
#: points of WebShop success on held-out tasks; asking Phase-E to resolve a fifth
#: of that on the more sensitive shaped metric is a deliberately conservative
#: target.
#:
#: It is not per benchmark, and deliberately so. Every reward this repo scores is
#: on [0, 1], so 0.05 is five points of it either way -- and on a binary reward it
#: is five points of success rate directly, which is the quantity the paper
#: compares. Splitting the target by benchmark would make the two experiments'
#: `|B|` decisions incomparable for no gain in either.
DEFAULT_TARGET_EFFECT = 0.05


def bootstrap_batch_std(
    rewards: list[float], batch_size: int, *, draws: int = 4000, seed: int = 0
) -> float:
    """Spread of $J_B$ when the *tasks* are resampled, not the rollouts.

    This is the variance pairing removes. It is reported only to show how much
    is being removed: an unpaired Phase-E would have to fight this number.
    """
    if not rewards or batch_size <= 0:
        return 0.0
    rng = random.Random(seed)
    means = [
        mean(rng.choice(rewards) for _ in range(batch_size))
        for _ in range(draws)
    ]
    return pstdev(means)


def within_task_sigma(reward_matrix: list[list[float]]) -> dict[str, float]:
    """Pooled per-task standard deviation across repeats of the same task.

    Tasks with a single observation carry no variance information and are
    dropped rather than counted as zero, which would bias the pool downwards.
    """
    variances = [variance(row) for row in reward_matrix if len(row) >= 2]
    if not variances:
        return {"sigma": 0.0, "tasks_used": 0, "deterministic_task_rate": 0.0}
    deterministic = sum(1 for value in variances if value == 0.0)
    return {
        "sigma": math.sqrt(mean(variances)),
        "tasks_used": len(variances),
        # A task whose reward never moves across repeats contributes no signal to
        # any Delta either; a high rate here means most of the batch is inert.
        "deterministic_task_rate": deterministic / len(variances),
    }


def flat_group_table(
    reward_matrix: list[list[float]], *, group_sizes: tuple[int, ...] | None = None
) -> list[dict[str, float]]:
    """Per group size $k$, the share of Phase-P groups that carry no gradient.

    Phase-P draws $k$ episodes on one $(x,h)$ unit and normalises within it, so a
    unit whose $k$ rewards are identical yields all-zero advantages and is
    skipped: those episodes are paid for and produce no update. The rate is a
    property of the task distribution rather than of the policy's competence,
    and it decides how much of the phase's budget survives.

    Subsampling $k$ of a task's observed repeats stands in for a fresh draw,
    which is exact here because the repeats are exchangeable -- they are reruns
    of one task under one harness. Every $k$-subset is counted rather than
    sampled, so the estimate carries no Monte-Carlo error of its own.

    All-zero and all-equal-nonzero are separated because they call for different
    responses: the first is a task the policy never solves, the second one it
    always solves the same way. Both are inert for GRPO, but only the first would
    become live if the policy improved.
    """
    usable = [row for row in reward_matrix if len(row) >= 2]
    if not usable:
        return []
    longest = min(len(row) for row in usable)
    sizes = group_sizes or tuple(range(2, longest + 1))
    rows: list[dict[str, float]] = []
    for size in sizes:
        if size > longest:
            continue
        flat = zero = same = total = 0
        for row in usable:
            for combination in itertools.combinations(row[:longest], size):
                total += 1
                if max(combination) - min(combination) >= 1e-9:
                    continue
                flat += 1
                if combination[0] == 0.0:
                    zero += 1
                else:
                    same += 1
        rows.append(
            {
                "k": size,
                "flat_rate": round(flat / total, 4),
                "all_zero_rate": round(zero / total, 4),
                "all_equal_nonzero_rate": round(same / total, 4),
                "trainable_share": round(1 - flat / total, 4),
                "subsets_counted": total,
            }
        )
    return rows


def reproducibility(reward_matrix: list[list[float]]) -> dict[str, float]:
    """Whether a pinned sampler seed reproduces a rerun exactly.

    If it does, Phase-E can buy the same comparison at a fraction of the noise:
    a baseline and a patched run sharing a seed produce identical trajectories on
    every task the patch does not actually touch, so those tasks contribute
    exactly zero to $\\Delta_B$ instead of contributing noise. That is the one
    variance reduction the paired reward cannot get any other way, and whether it
    is available depends on the sampling service, not on us.
    """
    rows = [row for row in reward_matrix if len(row) >= 2]
    if not rows:
        return {"tasks": 0, "identical_rate": 0.0, "mean_spread": 0.0, "max_spread": 0.0}
    spreads = [max(row) - min(row) for row in rows]
    return {
        "tasks": len(rows),
        "identical_rate": round(sum(1 for s in spreads if s < 1e-9) / len(rows), 4),
        "mean_spread": round(mean(spreads), 4),
        "max_spread": round(max(spreads), 4),
    }


def noise_table(
    sigma_w: float,
    *,
    batch_sizes: tuple[int, ...] = CANDIDATE_BATCH_SIZES,
    target_effect: float = DEFAULT_TARGET_EFFECT,
) -> list[dict[str, float]]:
    """Per batch size: the noise floor on $\\Delta_B$, and what it can resolve."""
    rows = []
    for size in batch_sizes:
        std_j = sigma_w / math.sqrt(size)
        std_independent = math.sqrt(2.0) * std_j
        rows.append(
            {
                "batch_size": size,
                "std_j_batch": round(std_j, 4),
                "std_delta_independent_baseline": round(std_independent, 4),
                "std_delta_shared_baseline": round(std_j, 4),
                # Two standard deviations of the shared-baseline comparison: the
                # smallest gain a single patch can be told apart from zero at
                # roughly 95% confidence.
                "min_detectable_effect": round(2.0 * std_j, 4),
                "resolves_target": bool(2.0 * std_j <= target_effect),
                "episodes_per_patch": 2 * size,
            }
        )
    return rows


def probe_sizing(
    sigma_w: float,
    *,
    packets: int,
    k: int,
    batch_sizes: tuple[int, ...] = CANDIDATE_BATCH_SIZES,
    target_effect: float = DEFAULT_TARGET_EFFECT,
    seconds_per_episode: float = 0.0,
    usd_per_episode: float = 0.0,
) -> list[dict[str, float]]:
    """Standard error of the *mean* $\\Delta$ over a whole probe, per batch size.

    A probe does not need any single patch to be significant. It asks whether the
    editor's patches are on average better than no patch, which is an average over
    `packets` x `k` of them, and that average is far tighter than its terms.

    The baseline rerun is what limits it. Sharing one baseline across a packet's K
    patches means a probe has only `packets` independent baseline draws however
    large K grows:

        Var(mean Delta) = sigma_w^2 (1 + 1/K) / (|B| * packets)

    Hence, at a fixed episode budget, spending it on more packets beats spending
    it on a larger K: raising K adds patched reruns that share an already-noisy
    baseline, while raising the packet count buys new baselines too.
    """
    rows = []
    for size in batch_sizes:
        se = sigma_w * math.sqrt((1.0 + 1.0 / k) / (size * packets))
        # Per packet: one baseline and K patched runs, each over both batches.
        episodes = 2 * size * packets * (1 + k)
        rows.append(
            {
                "batch_size": size,
                "se_mean_delta": round(se, 4),
                "min_detectable_mean_effect": round(2.0 * se, 4),
                "resolves_target": bool(2.0 * se <= target_effect),
                "episodes": episodes,
                "hours": round(episodes * seconds_per_episode / 3600, 2),
                "usd": round(episodes * usd_per_episode, 2),
            }
        )
    return rows


def recommend(
    single_patch_rows: list[dict[str, float]],
    probe_rows: list[dict[str, float]],
    *,
    packets: int,
    k: int,
    target_effect: float = DEFAULT_TARGET_EFFECT,
) -> dict[str, object]:
    """What $|B|$ to run Phase-E's probe at, and what it will and will not resolve."""
    affordable = next((row for row in probe_rows if row["resolves_target"]), probe_rows[-1])
    size = int(affordable["batch_size"])
    single = next(row for row in single_patch_rows if int(row["batch_size"]) == size)

    if affordable["resolves_target"]:
        reason = (
            f"at |B|={size}, {packets} packets x {k} patches resolve a mean gain of "
            f"{affordable['min_detectable_mean_effect']:.4f} shaped, at or below the "
            f"{target_effect:.4f} target, for {int(affordable['episodes'])} episodes"
        )
    else:
        reason = (
            f"no candidate batch lets {packets} packets x {k} patches resolve "
            f"{target_effect:.4f}; |B|={size} reaches "
            f"{affordable['min_detectable_mean_effect']:.4f}. Raise the packet count "
            "rather than K, which shares an already-noisy baseline."
        )

    return {
        "batch_size": size,
        "packets": packets,
        "k": k,
        "episodes": int(affordable["episodes"]),
        "usd": affordable["usd"],
        "hours": affordable["hours"],
        "target_effect": target_effect,
        "se_mean_delta": affordable["se_mean_delta"],
        "min_detectable_mean_effect": affordable["min_detectable_mean_effect"],
        "min_detectable_single_patch_effect": single["min_detectable_effect"],
        "reason": reason,
        "caveat": (
            f"a single patch at |B|={size} still carries a "
            f"{single['min_detectable_effect']:.4f} noise floor, so individual "
            "Delta values are rankings, not measurements; report the distribution "
            "over patches, never one patch's number"
        ),
    }


async def measure_rerun_variance(
    tasks: list[Task],
    spec: HarnessSpec,
    env: object,
    sampler: object,
    *,
    repeats: int,
    concurrency: int,
    token_counter: object | None,
    max_context_tokens: int | None,
    on_round: object | None = None,
) -> tuple[list[list[float]], list[Trajectory]]:
    """Run the same task set `repeats` times, returning per-task reward rows."""
    matrix: list[list[float]] = [[] for _ in tasks]
    everything: list[Trajectory] = []
    for round_index in range(repeats):
        trajectories = await run_batch(
            tasks,
            spec,
            env,
            sampler,  # type: ignore[arg-type]
            concurrency=concurrency,
            token_counter=token_counter,  # type: ignore[arg-type]
            max_context_tokens=max_context_tokens,
        )
        for position, trajectory in enumerate(trajectories):
            matrix[position].append(trajectory.reward)
        everything.extend(trajectories)
        if on_round is not None:
            on_round(round_index + 1, trajectories)  # type: ignore[operator]
    return matrix, everything


def _load_reference_rewards(path: Path) -> tuple[list[float], set[str]]:
    """Rewards from an eval's trajectories, with the benchmarks they came from.

    The benchmarks are returned so the caller can refuse a file from the wrong
    one. Episodes written before `--benchmark` existed carry no such field and
    are WebShop, matching `Trajectory`'s own default.
    """
    rewards: list[float] = []
    benchmarks: set[str] = set()
    with path.open() as handle:
        for line in handle:
            line = line.strip()
            if line:
                row = json.loads(line)
                rewards.append(float(row["reward"]))
                benchmarks.add(str(row.get("benchmark") or DEFAULT_BENCHMARK))
    return rewards, benchmarks


def episode_shape(trajectories: Sequence[Trajectory]) -> dict[str, Any]:
    """How the episodes ran, as the context sigma_w has to be read in.

    A high sigma_w means the environment is noisy and Phase-E needs a wide batch.
    It looks exactly the same when every episode is instead dying on the harness's
    own refusal streak, or being cut off mid-search by a step budget that is too
    short -- and those call for fixing the harness, not for widening the batch.
    Nothing in the reward matrix separates the three.
    """
    if not trajectories:
        return {}
    n = len(trajectories)
    signals = [t.runtime_signals() for t in trajectories]
    return {
        "end_reasons": dict(Counter(t.end_reason for t in trajectories).most_common()),
        "success_rate": round(sum(1 for t in trajectories if t.success) / n, 4),
        "turns_mean": round(mean(t.num_turns for t in trajectories), 2),
        "env_steps_mean": round(mean(t.env_steps for t in trajectories), 2),
        "unrecognised_actions_mean": round(mean(s["unrecognised_actions"] for s in signals), 2),
        "blocked_actions_mean": round(mean(s["blocked_actions"] for s in signals), 2),
        "repeated_actions_mean": round(mean(s["repeated_actions"] for s in signals), 2),
    }


def format_calibration(report: dict) -> str:
    within = report["within_task"]
    lines = [
        f"{report['label']}: {within['episodes']} episodes "
        f"({within['tasks']} tasks x {within['repeats']} repeats)",
        "",
        "within-task noise (what pairing cannot remove)",
        f"  sigma_w                 {within['sigma']:.4f}",
        f"  tasks with any variance {1 - within['deterministic_task_rate']:.2%}",
        f"  mean reward             {within['mean_reward']:.4f}",
    ]
    shape = report.get("episode_shape")
    if shape:
        lines += [
            "",
            "how the episodes ran (is that sigma_w the environment, or the harness?)",
            f"  success rate            {shape['success_rate']:.2%}",
            f"  turns / episode         {shape['turns_mean']:.2f}",
            f"  env steps / episode     {shape['env_steps_mean']:.2f}",
            f"  unrecognised / episode  {shape['unrecognised_actions_mean']:.2f}",
            f"  blocked / episode       {shape['blocked_actions_mean']:.2f}",
            f"  repeated / episode      {shape['repeated_actions_mean']:.2f}",
        ]
        for reason, count in shape["end_reasons"].items():
            lines.append(f"  ended `{reason}`{'':<10} {count} of {within['episodes']}")
    between = report.get("between_task")
    if between:
        lines += [
            "",
            f"between-task spread (removed by pairing, from {between['episodes']} reference episodes)",
            f"  sigma_b per task        {between['sigma_per_task']:.4f}",
        ]
    repro = report.get("reproducibility")
    if repro:
        lines += [
            "",
            f"seed reproducibility (sampler pinned to {report['config']['policy']['seed']})",
            f"  reruns identical        {repro['identical_rate']:.2%} of {repro['tasks']} tasks",
            f"  mean spread per task    {repro['mean_spread']:.4f}",
            f"  worst spread per task   {repro['max_spread']:.4f}",
        ]

    flats = report.get("flat_groups")
    if flats:
        lines += [
            "",
            "Phase-P groups that carry no gradient (identical rewards across k episodes)",
            "",
            f"  {'k':>3}  {'flat':>7}  {'all zero':>9}  {'all equal':>10}  {'trainable':>10}",
        ]
        for row in flats:
            lines.append(
                f"  {int(row['k']):>3}  {row['flat_rate']:>6.1%}  "
                f"{row['all_zero_rate']:>8.1%}  {row['all_equal_nonzero_rate']:>9.1%}  "
                f"{row['trainable_share']:>9.1%}"
            )

    lines += ["", "noise floor on a single patch's Delta_B", ""]
    lines.append(
        f"  {'|B|':>5}  {'std(J_B)':>9}  {'std(D) indep':>13}  "
        f"{'std(D) shared':>14}  {'2-sigma':>8}  {'eps/patch':>10}"
    )
    for row in report["delta_noise"]:
        lines.append(
            f"  {row['batch_size']:>5}  {row['std_j_batch']:>9.4f}  "
            f"{row['std_delta_independent_baseline']:>13.4f}  "
            f"{row['std_delta_shared_baseline']:>14.4f}  "
            f"{row['min_detectable_effect']:>8.4f}  {row['episodes_per_patch']:>10}"
        )

    sizing = report["probe_sizing"]
    recommendation = report["recommendation"]
    lines += [
        "",
        f"noise floor on the mean Delta over {recommendation['packets']} packets "
        f"x {recommendation['k']} patches",
        "",
        f"  {'|B|':>5}  {'SE(mean D)':>11}  {'2-sigma':>8}  {'episodes':>9}  "
        f"{'hours':>6}  {'usd':>7}",
    ]
    for row in sizing:
        lines.append(
            f"  {row['batch_size']:>5}  {row['se_mean_delta']:>11.4f}  "
            f"{row['min_detectable_mean_effect']:>8.4f}  {int(row['episodes']):>9}  "
            f"{row['hours']:>6.2f}  {row['usd']:>7.2f}"
        )
    lines += [
        "",
        f"recommended probe: |B| = {recommendation['batch_size']}, "
        f"{recommendation['packets']} packets x {recommendation['k']} patches "
        f"= {recommendation['episodes']} episodes "
        f"(${recommendation['usd']:.2f}, {recommendation['hours']:.1f} h)",
        f"  {recommendation['reason']}",
        f"  caveat: {recommendation['caveat']}",
    ]
    return "\n".join(lines)


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_benchmark_argument(parser)
    parser.add_argument("--split", default="train_sft")
    parser.add_argument("--tasks", type=int, default=24, help="distinct tasks to repeat")
    parser.add_argument("--repeats", type=int, default=4, help="reruns of the whole task set")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--target-effect", type=float, default=DEFAULT_TARGET_EFFECT)
    parser.add_argument("--probe-packets", type=int, default=8, help="packets the probe will run")
    parser.add_argument("--probe-k", type=int, default=4, help="patches sampled per packet")
    parser.add_argument(
        "--reference",
        default=str(RUNS_ROOT / "baseline_dev200" / "trajectories.jsonl"),
        help="trajectories to bootstrap the between-task spread from; '' to skip",
    )
    add_policy_arguments(parser)
    parser.add_argument("--out", default=None)
    parser.add_argument(
        "--from",
        dest="replay",
        default=None,
        help="recompute the report from an existing run directory, without sampling",
    )
    args = parser.parse_args()

    if args.replay:
        return _replay(Path(args.replay), args)

    if args.repeats < 2:
        print("--repeats must be at least 2; a single run carries no variance")
        return 2
    if args.seed is not None:
        # Same code path, opposite question. Without a seed this measures the
        # rerun noise; with one pinned it measures whether that noise can be
        # switched off, which is what decides whether common random numbers are
        # available to Phase-E. A sigma_w of zero here is the answer, not a bug.
        print(
            f"--seed {args.seed} pins the sampler: this run measures whether a rerun "
            f"reproduces, not how much it varies.\n"
        )

    bench = get_benchmark(args.benchmark)
    bench.check_split(args.split)
    spec = initial_harness(args.benchmark)
    tasks = list(bench.load_split(args.split)[args.offset : args.offset + args.tasks])
    if not tasks:
        print(f"no tasks in {args.split}[{args.offset}:{args.offset + args.tasks}]")
        return 2

    config: PolicyConfig = policy_config_from_args(args)
    sampler, token_counter = await build_policy_sampler(config, max_concurrency=args.concurrency)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    out_dir = Path(args.out) if args.out else RUNS_ROOT / f"calibration-{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)

    label = f"Delta_B noise under (phi0, {spec.name}) on {args.split}"
    print(f"{label}\n  {len(tasks)} tasks x {args.repeats} repeats = {len(tasks) * args.repeats} episodes")
    print(f"  writing to {out_dir}\n")

    started = time.perf_counter()

    def on_round(index: int, trajectories: list[Trajectory]) -> None:
        elapsed = time.perf_counter() - started
        batch_mean = mean(t.reward for t in trajectories) if trajectories else 0.0
        print(f"  repeat {index}/{args.repeats}  J_B={batch_mean:.4f}  {elapsed:.0f}s", flush=True)

    async with bench.open_client() as env:
        await env.health()
        matrix, trajectories = await measure_rerun_variance(
            tasks,
            spec,
            env,
            sampler,
            repeats=args.repeats,
            concurrency=args.concurrency,
            token_counter=token_counter,
            max_context_tokens=config.max_context_tokens,
            on_round=on_round,
        )
    wall = time.perf_counter() - started

    usage = sampler.usage() if hasattr(sampler, "usage") else {}
    prices = TokenPrices(
        prompt_per_mtok=TINKER_PRICE_PROMPT_PER_MTOK,
        cached_prompt_per_mtok=TINKER_PRICE_CACHED_PROMPT_PER_MTOK,
        completion_per_mtok=TINKER_PRICE_COMPLETION_PER_MTOK,
    )
    episodes = max(1, len(trajectories))
    usd_per_episode = (
        prices.cost(
            int(usage.get("prompt_tokens") or 0),
            int(usage.get("cached_prompt_tokens") or 0),
            int(usage.get("completion_tokens") or 0),
        )
        / episodes
    )

    report = _build_report(
        label=label,
        spec=spec,
        matrix=matrix,
        args=args,
        episodes=episodes,
        mean_reward=mean(t.reward for t in trajectories),
        seconds_per_episode=wall / episodes,
        usd_per_episode=usd_per_episode,
        extra_cost={"wall_seconds": round(wall, 1), "sampler_usage": usage},
        policy=config.to_dict(),
    )
    report["episode_shape"] = episode_shape(trajectories)

    (out_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    (out_dir / "rewards.json").write_text(
        json.dumps(
            {str(task.goal_index): row for task, row in zip(tasks, matrix)},
            indent=2,
        )
    )
    # The reward matrix alone cannot distinguish environment noise from a harness
    # that ends every episode the same wrong way, and sigma_w is what fixes |B|
    # for a whole experiment. On a benchmark being calibrated for the first time
    # that difference is the entire question, so keep the episodes.
    with (out_dir / "trajectories.jsonl").open("w") as handle:
        for trajectory in trajectories:
            handle.write(json.dumps(trajectory.to_dict(), ensure_ascii=False) + "\n")
    print("\n" + format_calibration(report))
    print(f"\nwrote {out_dir}")
    return 0


def _build_report(
    *,
    label: str,
    spec: HarnessSpec,
    matrix: list[list[float]],
    args: argparse.Namespace,
    episodes: int,
    mean_reward: float,
    seconds_per_episode: float,
    usd_per_episode: float,
    extra_cost: dict,
    policy: dict,
) -> dict:
    within = within_task_sigma(matrix)
    sigma_w = float(within["sigma"])
    single_rows = noise_table(sigma_w, target_effect=args.target_effect)
    probe_rows = probe_sizing(
        sigma_w,
        packets=args.probe_packets,
        k=args.probe_k,
        target_effect=args.target_effect,
        seconds_per_episode=seconds_per_episode,
        usd_per_episode=usd_per_episode,
    )

    report: dict = {
        "label": label,
        "harness": {"name": spec.name, "fingerprint": spec.fingerprint()},
        "within_task": {
            "benchmark": args.benchmark,
            "split": args.split,
            "offset": args.offset,
            "tasks": len(matrix),
            "repeats": args.repeats,
            "episodes": episodes,
            "sigma": round(sigma_w, 4),
            "tasks_used": within["tasks_used"],
            "deterministic_task_rate": round(float(within["deterministic_task_rate"]), 4),
            "mean_reward": round(mean_reward, 4),
            "batch_means": [round(mean(column), 4) for column in zip(*matrix)] if matrix else [],
        },
        # How much of Phase-P's budget survives group normalisation, per group size.
        "flat_groups": flat_group_table(matrix),
        "delta_noise": single_rows,
        "probe_sizing": probe_rows,
        "recommendation": recommend(
            single_rows,
            probe_rows,
            packets=args.probe_packets,
            k=args.probe_k,
            target_effect=args.target_effect,
        ),
        "cost": {
            **extra_cost,
            "wall_seconds_per_episode": round(seconds_per_episode, 2),
            "usd_per_episode": round(usd_per_episode, 6),
        },
        "config": {"policy": policy, "concurrency": args.concurrency},
    }
    if policy.get("seed") is not None:
        report["reproducibility"] = reproducibility(matrix)

    reference = Path(args.reference) if args.reference else None
    if reference and not reference.exists():
        # Not fatal: the default points at a WebShop baseline that a fresh
        # checkout has not run. Said out loud, though, because the between-task
        # block simply going missing is otherwise indistinguishable from a typo.
        print(f"  no between-task reference at {reference}; skipping that block\n")
    elif reference:
        rewards, benchmarks = _load_reference_rewards(reference)
        if benchmarks != {args.benchmark}:
            # The default is WebShop's baseline, so calibrating another benchmark
            # without overriding it would otherwise file WebShop's spread in this
            # benchmark's report, where it looks like a finding.
            raise SystemExit(
                f"--reference {reference} holds {sorted(benchmarks)} episodes, but this is "
                f"a {args.benchmark!r} calibration. Pass a {args.benchmark} baseline's "
                f"trajectories.jsonl, or --reference '' to skip the between-task block."
            )
        report["between_task"] = {
            "source": str(reference),
            "episodes": len(rewards),
            "sigma_per_task": round(pstdev(rewards), 4) if len(rewards) > 1 else 0.0,
            "bootstrap_std_j_batch": {
                str(size): round(bootstrap_batch_std(rewards, size), 4)
                for size in CANDIDATE_BATCH_SIZES
            },
        }
    return report


def _replay(run_dir: Path, args: argparse.Namespace) -> int:
    """Rebuild a report from a finished run's rewards, without sampling again."""
    rewards_path = run_dir / "rewards.json"
    report_path = run_dir / "report.json"
    if not rewards_path.exists() or not report_path.exists():
        print(f"{run_dir} does not hold both rewards.json and report.json")
        return 2
    previous = json.loads(report_path.read_text())
    matrix = [list(map(float, row)) for row in json.loads(rewards_path.read_text()).values()]
    flat = [value for row in matrix for value in row]
    cost = previous.get("cost", {})
    within = previous.get("within_task", {})
    args.repeats = int(within.get("repeats") or args.repeats)
    # Inherited, not taken from the flag: a replay describes the run that already
    # happened. Reports written before `--benchmark` existed are WebShop.
    args.benchmark = within.get("benchmark") or args.benchmark
    args.split = within.get("split") or args.split
    args.offset = int(within.get("offset") or 0)

    usage = cost.get("sampler_usage") or {}
    usd_per_episode = float(cost.get("usd_per_episode") or 0.0)
    if not usd_per_episode and usage and flat:
        prices = TokenPrices(
            prompt_per_mtok=TINKER_PRICE_PROMPT_PER_MTOK,
            cached_prompt_per_mtok=TINKER_PRICE_CACHED_PROMPT_PER_MTOK,
            completion_per_mtok=TINKER_PRICE_COMPLETION_PER_MTOK,
        )
        usd_per_episode = (
            prices.cost(
                int(usage.get("prompt_tokens") or 0),
                int(usage.get("cached_prompt_tokens") or 0),
                int(usage.get("completion_tokens") or 0),
            )
            / len(flat)
        )

    report = _build_report(
        label=previous.get("label", "recomputed"),
        spec=initial_harness(args.benchmark),
        matrix=matrix,
        args=args,
        episodes=len(flat),
        mean_reward=mean(flat) if flat else 0.0,
        seconds_per_episode=float(cost.get("wall_seconds_per_episode") or 0.0),
        usd_per_episode=usd_per_episode,
        extra_cost={"wall_seconds": cost.get("wall_seconds"), "sampler_usage": usage},
        policy=previous.get("config", {}).get("policy", {}),
    )
    # Recomputed rather than copied, so a replay of a run recorded before this
    # block existed gains it, and one whose episodes were not kept keeps the
    # previous value rather than silently losing it.
    episodes_path = run_dir / "trajectories.jsonl"
    if episodes_path.exists():
        report["episode_shape"] = episode_shape(
            [
                Trajectory.from_dict(json.loads(line))
                for line in episodes_path.open()
                if line.strip()
            ]
        )
    elif previous.get("episode_shape"):
        report["episode_shape"] = previous["episode_shape"]
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(format_calibration(report))
    print(f"\nrewrote {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))

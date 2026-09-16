"""Phase-P: turn task outcome into policy weights with GRPO.

    python -m duet.train.phase_p --harness runs/phase-e-.../harness.json --pool h0

Algorithm 1 steps 19-24. One round takes the same task block $\\mathcal B_t$ the
round's Phase-E consumed, draws training units from it, and for each unit rolls
out $K$ episodes, normalises their rewards within the unit and takes a gradient
step. The editor is frozen throughout: nothing here changes $\\theta$ or the
harness, and the only weights that move are the policy's.

The unit is a *pair* $(x,h)$ and not a task. With probability $\\rho$ the unit
runs on the harness this round produced; otherwise on a harness drawn uniformly
from $\\Omega_t$, the pool of everything deployed so far. That is what keeps the
policy from binding to the newest runtime alone -- a policy trained only against
$h_{t+1}$ learns to depend on whatever that patch happens to do, and a later
round that edits or deletes the hook takes the policy's competence with it.

Fixing $(x,h)$ before drawing the group is what makes the comparison mean
anything. Two tasks differ in difficulty and two harnesses differ in how much
help they give, so a group spanning either would report those differences as
policy quality. Within a unit the only thing that varies is what the policy did.

Credit is assigned per episode, not per turn. The verifier scores a purchase,
not a click, so every turn of a trajectory carries that trajectory's advantage;
nothing here claims to know which of eight turns was the one that mattered.

Two differences from Phase-E are worth stating because they are deliberate.
Sampling must be unseeded -- a fixed seed would draw $K$ identical episodes and
every group would be flat. And an episode that failed on infrastructure is
dropped from its group rather than scored zero: a lost environment lease is not
something the policy did, and training on it would teach that the actions
leading up to it were bad. Phase-E scores an illegal patch zero precisely
because that *is* something the editor did.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import random
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from duet.config import POLICY_MODEL, RUNS_ROOT, claim_output_dir, load_dotenv
from duet.envs.registry import DEFAULT_BENCHMARK, Task, add_benchmark_argument, get_benchmark
from duet.harness.spec import HarnessSpec
from duet.phase_e.batches import make_paired_batches
from duet.phase_e.score import cost_block, load_harness
from duet.rollout.driver import run_episode
from duet.rollout.sampler import TracingSampler, TurnSample
from duet.rollout.trajectory import END_ERROR, Trajectory
from duet.train.grpo import bundles_of, datum_from_sample, normalise_advantages


@dataclass
class PhasePConfig:
    """One round of policy training: what to roll out, rank and step on."""

    #: Training weights to resume from, as saved by `save_state`. Empty means the
    #: base model, which is what round 0 wants: the policy is not cold-started,
    #: so $\\phi_0$ is the untouched base and its first update happens here.
    state_path: str = ""
    base_model: str = POLICY_MODEL.base_model
    #: Must match what the checkpoint was trained under. A mismatch silently
    #: changes the token layout between rollout and training, which is the classic
    #: way an RL run reports a loss and learns nothing.
    renderer_name: str = POLICY_MODEL.renderer_name
    lora_rank: int = 32
    learning_rate: float = 1e-5

    #: Episodes per unit. This is the group GRPO normalises over.
    k: int = 8
    #: $(x,h)$ units drawn for the round, and how many share one optimiser step.
    #: The round costs `units * k` episodes, so §4.1's ~500-episode Phase-P budget
    #: is `--units 64` against $K=8$.
    units: int = 64
    bundle_size: int = 4
    #: Probability that a unit trains on this round's harness rather than on a
    #: draw from $\\Omega_t$. Algorithm 1 leaves the value open; this is a
    #: default, not a pre-registered constant.
    rho: float = 0.8

    temperature: float = POLICY_MODEL.temperature
    max_tokens: int = POLICY_MODEL.max_tokens_per_turn
    max_context_tokens: int = POLICY_MODEL.max_context_tokens

    num_substeps: int = 1
    loss_fn: str = "importance_sampling"
    #: Turns longer than this are dropped from the step rather than truncated. A
    #: truncated sequence would train the policy on an action it never took.
    max_length: int = 32_768
    #: Draws the units: which tasks, and which harness each one gets. Distinct
    #: from the sampler's seed, which stays unset -- see the module docstring.
    draw_seed: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_pool(sources: Sequence[str], benchmark: str = DEFAULT_BENCHMARK) -> list[HarnessSpec]:
    """$\\Omega_t$, deduplicated by value.

    §3.2 asks for a set, and `fingerprint` is the behavioural hash that makes
    that a set: two harnesses reached by different patch lineages but running the
    same hook bodies under the same params are one member, so a round that
    installed a no-op cannot inflate the pool and dilute the draw.
    """
    pool: list[HarnessSpec] = []
    seen: set[str] = set()
    for source in sources:
        spec = load_harness(source, benchmark)
        if spec.fingerprint() in seen:
            continue
        seen.add(spec.fingerprint())
        pool.append(spec)
    if not pool:
        raise ValueError("the harness pool is empty; pass at least --pool h0")
    return pool


@dataclass(frozen=True)
class Unit:
    """One policy training unit: a task, and the harness it is trained under."""

    index: int
    task: Task
    spec: HarnessSpec
    #: Whether $\\rho$ sent this unit to $\\Omega_t$ instead of the current harness.
    from_history: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "goal_index": self.task.goal_index,
            "harness_fingerprint": self.spec.fingerprint(),
            "from_history": self.from_history,
        }


def draw_units(
    tasks: Sequence[Task],
    current: HarnessSpec,
    pool: Sequence[HarnessSpec],
    *,
    count: int,
    rho: float,
    seed: int,
) -> list[Unit]:
    """Step 20: draw each unit's task from $\\mathcal B_t$ and its harness by $\\rho$.

    Tasks are drawn without replacement. Two units on the same task would be two
    groups ranking the same episodes against different baselines, which spends
    rollouts to learn the same comparison twice.
    """
    if not 0.0 <= rho <= 1.0:
        raise ValueError(f"rho must be a probability, got {rho}")
    if count > len(tasks):
        raise ValueError(
            f"{count} units need {count} distinct tasks, the block holds {len(tasks)}"
        )

    rng = random.Random(seed)
    units: list[Unit] = []
    for index, task in enumerate(rng.sample(list(tasks), count)):
        from_history = rng.random() >= rho
        spec = pool[rng.randrange(len(pool))] if from_history else current
        units.append(Unit(index=index, task=task, spec=spec, from_history=from_history))
    return units


async def run_unit(
    unit: Unit,
    env: Any,
    sampler: TracingSampler,
    *,
    k: int,
    episodes: asyncio.Semaphore,
    max_context_tokens: int,
) -> dict[str, Any]:
    """Step 21: $K$ episodes on one unit, ranked against each other.

    The trace is opened inside each episode's own task so that $K$ interleaved
    rollouts land in $K$ separate lists; see `TracingSampler.recording`.
    """

    async def one() -> tuple[Trajectory, list[TurnSample]]:
        async with episodes:
            with sampler.recording() as turns:
                trajectory = await run_episode(
                    unit.task,
                    unit.spec,
                    env,
                    sampler,
                    token_counter=sampler.count_tokens,
                    max_context_tokens=max_context_tokens,
                )
        return trajectory, turns

    drawn = await asyncio.gather(*(one() for _ in range(k)))
    kept = [(trajectory, turns) for trajectory, turns in drawn if trajectory.end_reason != END_ERROR]
    trajectories = [trajectory for trajectory, _ in kept]
    return {
        "unit": unit,
        "trajectories": trajectories,
        "traces": [turns for _, turns in kept],
        "advantages": normalise_advantages([trajectory.reward for trajectory in trajectories]),
        "errored": len(drawn) - len(kept),
    }


def bundle_data(
    rows: Sequence[dict[str, Any]], *, max_length: int
) -> tuple[list[Any], dict[str, int]]:
    """Every trainable turn in a bundle, with the reasons the rest were not.

    Units whose rewards are all equal are skipped. Their advantages are zero by
    construction, so they would contribute an exactly zero gradient at the price
    of a forward pass over every turn of every episode in the group.
    """
    data: list[Any] = []
    counts = {
        "episodes": 0,
        "turns": 0,
        "trained": 0,
        "flat_units": 0,
        "untrainable": 0,
        "too_long": 0,
    }
    for row in rows:
        advantages = row["advantages"]
        counts["episodes"] += len(row["trajectories"])
        counts["turns"] += sum(len(turns) for turns in row["traces"])
        if not advantages or all(abs(value) < 1e-12 for value in advantages):
            counts["flat_units"] += 1
            continue
        for turns, advantage in zip(row["traces"], advantages):
            for turn in turns:
                if not turn.trainable:
                    counts["untrainable"] += 1
                    continue
                datum = datum_from_sample(
                    turn.prompt, turn.tokens, turn.logprobs, advantage, max_length=max_length
                )
                if datum is None:
                    counts["too_long"] += 1
                    continue
                data.append(datum)
                counts["trained"] += 1
    return data, counts


def bundle_metrics(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """What a bundle did, in the terms the round is judged by.

    `unrecognised_mean` is reported for the same reason Phase-E leads with
    `legal`: it is the quantity most likely to move in the wrong direction. The
    policy is not cold-started, so its grip on the action protocol is something
    this phase can lose as well as gain, and the shaped reward will not always
    say so loudly.
    """
    trajectories = [trajectory for row in rows for trajectory in row["trajectories"]]
    rewards = [trajectory.reward for trajectory in trajectories]
    advantages = [value for row in rows for value in row["advantages"]]
    turns = [trajectory.num_turns for trajectory in trajectories]
    unrecognised = [
        sum(1 for turn in trajectory.turns if turn.action and not turn.action_recognised)
        for trajectory in trajectories
    ]

    def mean(values: Sequence[float]) -> float:
        return round(sum(values) / len(values), 4) if values else 0.0

    return {
        "units": len(rows),
        "episodes": len(trajectories),
        "errored": sum(int(row["errored"]) for row in rows),
        "from_history": sum(1 for row in rows if row["unit"].from_history),
        "reward_mean": mean(rewards),
        "success_rate": mean([1.0 if trajectory.success else 0.0 for trajectory in trajectories]),
        "best_of_k": mean(
            [
                max((trajectory.reward for trajectory in row["trajectories"]), default=0.0)
                for row in rows
            ]
        ),
        "turns_mean": mean(turns),
        "unrecognised_mean": mean(unrecognised),
        "advantage_absmean": mean([abs(value) for value in advantages]),
    }


class _Usage:
    """Adapts the round's summed token counts to what `cost_block` reads.

    A bundle gets a fresh sampler because it samples from fresh weights, so no
    single sampler saw the whole round.
    """

    def __init__(self, totals: dict[str, int]) -> None:
        self._totals = totals

    def usage(self) -> dict[str, int]:
        return dict(self._totals)


async def run_phase_p(config: PhasePConfig, args: argparse.Namespace, out_dir: Path) -> dict[str, Any]:
    """Steps 19-24 for one round, returning the report and the new checkpoint."""
    load_dotenv()
    import os

    if not os.environ.get("TINKER_API_KEY"):
        raise SystemExit("TINKER_API_KEY is not set. Export it, or add it to .env at the repo root.")

    import tinker
    from tinker_cookbook import renderers, tokenizer_utils
    from tinker_cookbook.rl.train import train_step

    out_dir.mkdir(parents=True, exist_ok=True)
    lock = claim_output_dir(out_dir)  # noqa: F841 - the lock lives as long as this handle
    (out_dir / "report.json").unlink(missing_ok=True)

    current = load_harness(args.harness, args.benchmark)
    pool = load_pool(
        [source.strip() for source in args.pool.split(",") if source.strip()], args.benchmark
    )
    # $\mathcal B_t$, derived exactly as Phase-E derives it: given the same flags,
    # both phases of a round provably train on the same block rather than on two
    # samples that merely came from the same split.
    bench = get_benchmark(args.benchmark)
    bench.check_split(args.split)
    batches = make_paired_batches(
        bench.load_split(args.split),
        batch_size=args.batch_size,
        count=args.packets,
        seed=args.batch_seed,
        offset=args.batch_offset,
    )
    block = [task for batch in batches for task in (*batch.evidence, *batch.transfer)]
    units = draw_units(
        block, current, pool, count=config.units, rho=config.rho, seed=config.draw_seed
    )
    bundles = bundles_of(units, config.bundle_size)

    service = tinker.ServiceClient()
    tokenizer = tokenizer_utils.get_tokenizer(config.base_model)
    renderer = renderers.get_renderer(config.renderer_name, tokenizer, model_name=config.base_model)
    training = await service.create_lora_training_client_async(
        base_model=config.base_model, rank=config.lora_rank
    )
    if config.state_path:
        await (await training.load_state_async(config.state_path)).result_async()

    episodes = asyncio.Semaphore(max(1, args.concurrency))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    started = time.perf_counter()
    from_history = sum(1 for unit in units if unit.from_history)
    print(
        f"phase-p: {config.units} units x k={config.k} = {config.units * config.k} episodes "
        f"in {len(bundles)} bundles"
    )
    print(f"  policy {config.base_model} from {config.state_path or 'base weights, untrained'}")
    print(
        f"  harness {current.name} ({current.fingerprint()}), rho={config.rho} sent "
        f"{from_history}/{len(units)} units to a pool of {len(pool)}"
    )
    print(f"  writing to {out_dir}\n")

    steps: list[dict[str, Any]] = []
    totals = {"requests": 0, "prompt_tokens": 0, "cached_prompt_tokens": 0, "completion_tokens": 0}

    def write_report(model_path: str | None, state_path: str | None) -> dict[str, Any]:
        """Written after every bundle, for the reason cold start learned it.

        A round is hours of paid rollouts. A checkpoint whose address only
        appears in the final report is lost to any interruption before it.
        """
        report = {
            "model_path": model_path,
            "state_path": state_path,
            "config": config.to_dict(),
            "block": {
                "benchmark": bench.name,
                "split": args.split,
                "batch_size": args.batch_size,
                "packets": args.packets,
                "batch_seed": args.batch_seed,
                "batch_offset": args.batch_offset,
                "tasks": len(block),
            },
            "harness": {
                "current": {"name": current.name, "fingerprint": current.fingerprint()},
                "pool": [
                    {"name": spec.name, "fingerprint": spec.fingerprint()} for spec in pool
                ],
                "units_from_history": from_history,
            },
            "steps": steps,
            "sampler_usage": dict(totals),
            "wall_seconds": round(time.perf_counter() - started, 1),
        }
        (out_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
        return report

    model_path: str | None = None
    state_path: str | None = None

    with contextlib.ExitStack() as files:
        units_out = files.enter_context((out_dir / "units.jsonl").open("w"))

        async with bench.open_client() as env:
            await env.health()

            for index, bundle in enumerate(bundles):
                # Step 19. Every episode in this bundle is drawn from these
                # weights, and they stop being the live ones the moment the
                # optimiser runs at the end of it. The checkpoint behind this
                # client is ephemeral; the durable pair is saved after the step.
                sampling_client = await training.save_weights_and_get_sampling_client_async()
                sampler = TracingSampler(
                    sampling_client,
                    renderer,
                    max_tokens=config.max_tokens,
                    temperature=config.temperature,
                    max_concurrency=max(1, args.concurrency),
                    seed=None,
                )

                rows = list(
                    await asyncio.gather(
                        *(
                            run_unit(
                                unit,
                                env,
                                sampler,
                                k=config.k,
                                episodes=episodes,
                                max_context_tokens=config.max_context_tokens,
                            )
                            for unit in bundle
                        )
                    )
                )
                for row in rows:
                    units_out.write(
                        json.dumps(
                            {
                                "bundle": index,
                                **row["unit"].to_dict(),
                                "errored": row["errored"],
                                "rewards": [
                                    round(trajectory.reward, 4) for trajectory in row["trajectories"]
                                ],
                                "advantages": [round(value, 4) for value in row["advantages"]],
                                "end_reasons": [
                                    trajectory.end_reason for trajectory in row["trajectories"]
                                ],
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                units_out.flush()

                metrics = bundle_metrics(rows)
                data, counts = bundle_data(rows, max_length=config.max_length)
                # Step 23. Nothing to step on is not an error: a bundle whose
                # units were all flat says the policy drew $K$ indistinguishable
                # episodes, which is information about the policy, not a fault.
                if data:
                    await train_step(
                        data,
                        training,
                        learning_rate=config.learning_rate,
                        num_substeps=min(config.num_substeps, len(data)),
                        loss_fn=config.loss_fn,
                    )

                usage = sampler.usage()
                for key in totals:
                    totals[key] += int(usage.get(key, 0))

                elapsed = time.perf_counter() - started
                steps.append({"bundle": index, **metrics, **counts, "seconds": round(elapsed, 1)})
                print(
                    f"  bundle {index}  r={metrics['reward_mean']:.4f}  "
                    f"success={metrics['success_rate']:.0%}  "
                    f"best-of-k={metrics['best_of_k']:.4f}  "
                    f"unrec={metrics['unrecognised_mean']:.2f}  "
                    f"|A|={metrics['advantage_absmean']:.3f}  "
                    f"trained {counts['trained']}/{counts['turns']} turns"
                    + (f"  flat {counts['flat_units']}" if counts["flat_units"] else "")
                    + (f"  errored {metrics['errored']}" if metrics["errored"] else "")
                    + f"  [{elapsed:.0f}s]",
                    flush=True,
                )

                saved = await (
                    await training.save_weights_for_sampler_async(name=f"phase-p-{stamp}-m{index}")
                ).result_async()
                state = await (
                    await training.save_state_async(name=f"phase-p-{stamp}-m{index}")
                ).result_async()
                model_path, state_path = str(saved.path), str(state.path)
                write_report(model_path, state_path)

    report = write_report(model_path, state_path)
    report["cost"] = cost_block(
        _Usage(totals), report["wall_seconds"], sum(int(step["episodes"]) for step in steps)
    )
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    return report


def build_parser() -> argparse.ArgumentParser:
    """The round's flags, exposed so the loop can call this phase as the CLI does.

    See `duet.train.phase_e.build_parser` for why the loop goes through argv.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    add_benchmark_argument(parser)
    parser.add_argument("--state", default="", help="policy training weights to resume from")
    parser.add_argument(
        "--harness",
        default="h0",
        help="this round's harness: 'h0', 'empty', 'degraded:<name>', or a path to a harness JSON",
    )
    parser.add_argument(
        "--pool",
        default="h0",
        help="comma-separated Omega_t, the harnesses already deployed; deduplicated by value",
    )
    parser.add_argument("--units", type=int, default=64, help="(x, h) units for the round")
    parser.add_argument("--k", type=int, default=8, help="episodes rolled out per unit")
    parser.add_argument("--bundle-size", type=int, default=4, help="units per optimiser step")
    parser.add_argument("--rho", type=float, default=0.8, help="P(unit trains on this round's harness)")
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--lora-rank", type=int, default=32)
    parser.add_argument("--num-substeps", type=int, default=1)
    parser.add_argument("--loss-fn", default="importance_sampling")
    parser.add_argument("--max-length", type=int, default=32_768)
    parser.add_argument("--draw-seed", type=int, default=0, help="draws the units")
    # The task block, spelled exactly as Phase-E spells it so a round can hand
    # both phases the same flags and get the same $\mathcal B_t$.
    # $\mathcal T$, not `train` and not `train_sft`. §4.1 keeps the SFT partition
    # out of both online phases, and the whole of `train` would put it back in.
    parser.add_argument("--split", default="train_rl")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--packets", type=int, default=8, help="paired batches making up the block")
    parser.add_argument("--batch-seed", type=int, default=20260603)
    parser.add_argument("--batch-offset", type=int, default=0)
    parser.add_argument("--concurrency", type=int, default=16, help="episodes in flight")
    parser.add_argument("--base-model", default=POLICY_MODEL.base_model)
    parser.add_argument("--renderer", default=POLICY_MODEL.renderer_name)
    parser.add_argument("--temperature", type=float, default=POLICY_MODEL.temperature)
    parser.add_argument("--max-tokens", type=int, default=POLICY_MODEL.max_tokens_per_turn)
    parser.add_argument("--max-context-tokens", type=int, default=POLICY_MODEL.max_context_tokens)
    parser.add_argument("--out", default=None)
    return parser


def config_from_args(args: argparse.Namespace) -> PhasePConfig:
    return PhasePConfig(
        state_path=args.state,
        base_model=args.base_model,
        renderer_name=args.renderer,
        lora_rank=args.lora_rank,
        learning_rate=args.learning_rate,
        k=args.k,
        units=args.units,
        bundle_size=args.bundle_size,
        rho=args.rho,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        max_context_tokens=args.max_context_tokens,
        num_substeps=args.num_substeps,
        loss_fn=args.loss_fn,
        max_length=args.max_length,
        draw_seed=args.draw_seed,
    )


async def main() -> int:
    args = build_parser().parse_args()
    config = config_from_args(args)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    out_dir = Path(args.out) if args.out else RUNS_ROOT / f"phase-p-{stamp}"
    report = await run_phase_p(config, args, out_dir)

    print(f"\n  {len(report['steps'])} bundles in {report['wall_seconds']:.0f}s")
    for step in report["steps"]:
        print(
            f"  bundle {step['bundle']}  r={step['reward_mean']:.4f}  "
            f"success={step['success_rate']:.0%}  trained {step['trained']} turns"
        )
    print(f"\nmodel_path: {report['model_path']}")
    print(f"state_path: {report['state_path']}")
    print(f"wrote {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))

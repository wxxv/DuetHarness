"""Collect the cold-start set, across the harnesses that produce each action.

    python -m duet.phase_e.collect --dry-run     # the plan, before paying for it
    python -m duet.phase_e.collect --out runs/coldstart_full

Section 3.3 wants demonstrations covering `add_hook`, `replace_hook`,
`delete_hook` and `set_param`. A teacher shown $h_0$ writes the first two and
nothing else, so this runs several legs: most of the budget against $h_0$, and
the rest against harnesses from `degraded.py` that are broken in a way the
missing actions repair. Each leg is an ordinary probe -- same packet, same
paired-batch reward, same rerun -- so a demonstration earns its place the same
way whichever leg produced it.

Legs run as separate processes because a probe locks its output directory, and
`--parallel` at a time. That flag and `--concurrency` together decide how much
of the env service this collection actually uses: a leg keeps `--concurrency`
episodes in flight, so the total is the product, and it is the product that has
to be matched to the service's slots. Neither number can be left to a default
without reading the other -- forwarding nothing and letting the probe's own
default stand is how a collection ends up running 32 episodes at once against
96 provisioned slots -- so the plan prints the product before it spends
anything. They share one batch seed and divide the shuffle by offset,
so between them they consume the split rather than each resampling it. The
first collection gave every leg its own seed instead: its 1,600 draws reached
1,401 of the 5,293 tasks, drew 189 of them more than once, and left 96 serving
as one leg's evidence and another's transfer -- the half the editor must not
see.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import sys
import time
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Sequence

from duet.config import RUNS_ROOT
from duet.envs.registry import DEFAULT_BENCHMARK, add_benchmark_argument, get_benchmark
from duet.phase_e.batches import pool_capacity
from duet.rollout.policy import add_policy_arguments


#: One shuffle for the whole collection. Legs take consecutive slices of it, so
#: this is the only thing that decides which task lands in which leg -- change
#: it and the split is re-diced from scratch.
COLLECTION_SEED = 20260624

#: Sized from the 50-packet pilot's measured yield, because these harnesses are
#: the only source of the two actions h0 never writes. The pilot's fifty packets
#: produced thirteen `delete_hook` and eight `set_param` against five hundred
#: `add_hook`; left at that size while h0 grew to cover the split, the two would
#: have landed near 2% of the corpus.
#:
#: The budget is not spread evenly over the five, because their yields differ
#: and so does what a further packet buys. `nagging`, `both_hooks` and
#: `bouncing` reach `delete_hook` -- 1.5, 1.67 and 0.67 of them per packet, at
#: the four proposals per packet the pilot sampled, so a little less at the
#: three this defaults to -- which is the action Phase-E needs most, since a
#: running loop accumulates hooks the editor itself added and some have to come
#: back out. `starved`
#: yields the most demonstrations per packet and the least variety: seven of the
#: pilot's eight were the same parameter change, so more of it is mostly copies.
#: `hurried` writes only `add_hook` and `replace_hook`, which h0 supplies by the
#: hundred, so it stays at the two packets that prove the harness runs.
#:
#: `set_param` is the one action a teacher will not reach for on its own, even
#: with a block budget of zero its rewrite cannot spend, so that leg asks for it
#: by whitelist rather than hoping.
#: Sized in *proposals* rather than packets, which is the quantity the pilot
#: actually measured and the one that transfers. A packet yields `k` proposals,
#: so a collection that raises `k` needs proportionally fewer packets for the
#: same yield -- and ALFWorld has to raise it, since its `train_sft` pairs into
#: 55 batches against WebShop's 165. Expressed in packets these budgets would
#: have eaten 40 of those 55 and left the corpus three-quarters derived from
#: harnesses deliberately broken, which is not what Phase-E ever runs against.
#: At WebShop's k=3 the divisions below reproduce its original 12/10/10/6/2.
#:
#: (leg name, degraded harness, proposals, patch action whitelist)
_DEGRADED_LEGS: dict[str, tuple[tuple[str, str, int, str], ...]] = {
    "webshop": (
        ("nagging", "degraded:nagging", 36, "all"),
        ("bouncing", "degraded:bouncing", 30, "all"),
        ("both_hooks", "degraded:both_hooks", 30, "all"),
        ("starved_param", "degraded:starved", 18, "set_param"),
        ("hurried", "degraded:hurried", 6, "all"),
    ),
    # `amnesiac` stands where WebShop puts `starved`: ALFWorld's observations are
    # smaller than the smallest legal `max_obs_chars`, so that leg would buy a
    # batch identical to h0's. See `degraded.starved`.
    "alfworld": (
        ("nagging", "degraded:nagging", 36, "all"),
        ("bouncing", "degraded:bouncing", 30, "all"),
        ("both_hooks", "degraded:both_hooks", 30, "all"),
        ("amnesiac_param", "degraded:amnesiac", 18, "set_param"),
        ("hurried", "degraded:hurried", 6, "all"),
    ),
    # Same legs as ALFWorld, and for the same reason: `starved` cannot truncate
    # a schema-plus-result observation, so `amnesiac` is the `set_param` source.
    # `train_sft` pairs into 72 batches; collect at k=6 so the degraded budget
    # stays 20 packets and h0 keeps the majority.
    "dbbench": (
        ("nagging", "degraded:nagging", 36, "all"),
        ("bouncing", "degraded:bouncing", 30, "all"),
        ("both_hooks", "degraded:both_hooks", 30, "all"),
        ("amnesiac_param", "degraded:amnesiac", 18, "set_param"),
        ("hurried", "degraded:hurried", 6, "all"),
    ),
}

#: Proposals per packet the leg budgets above were measured at.
PILOT_K = 3

#: Batches per h0 leg. A leg is the unit of restart -- it holds one directory
#: lock and one process -- so this trades the cost of a rerun against the number
#: of output directories to merge.
H0_LEG_SIZE = 25


def degraded_legs(benchmark: str, k: int) -> tuple[tuple[str, str, int, str], ...]:
    """The degraded legs for a benchmark, in packets at this `k`.

    Rounded up, because these budgets buy coverage of two actions the rest of
    the collection cannot produce at all; a leg rounded down to nothing would
    remove the only source of one of them.
    """
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")
    if benchmark not in _DEGRADED_LEGS:
        raise ValueError(
            f"no cold-start legs for benchmark {benchmark!r}; have {sorted(_DEGRADED_LEGS)}"
        )
    return tuple(
        (name, harness, -(-proposals // k), actions)
        for name, harness, proposals, actions in _DEGRADED_LEGS[benchmark]
    )


@dataclass(frozen=True)
class Leg:
    """One probe run, and what it is expected to contribute."""

    name: str
    harness: str
    packets: int
    offset: int
    actions: str = "all"

    def out_dir(self, root: Path) -> Path:
        return root / self.name


def plan_covering(
    capacity: int,
    *,
    benchmark: str = DEFAULT_BENCHMARK,
    k: int = PILOT_K,
    leg_size: int = H0_LEG_SIZE,
) -> tuple[Leg, ...]:
    """Divide `capacity` paired batches between the legs, leaving none unspent.

    h0 takes everything the degraded legs do not, because that is the harness
    the editor is being trained to patch. Offsets are assigned over the whole
    plan and stored on the leg, so `--only` can resume one leg onto exactly the
    batches it was always going to run rather than onto another leg's tasks.
    """
    degraded = degraded_legs(benchmark, k)
    reserved = sum(packets for _, _, packets, _ in degraded)
    if capacity <= reserved:
        raise ValueError(
            f"capacity {capacity} leaves nothing for h0 after {reserved} degraded batches"
        )

    legs: list[Leg] = []
    offset = 0
    remaining = capacity - reserved
    for number in range((remaining + leg_size - 1) // leg_size):
        packets = min(leg_size, remaining - number * leg_size)
        legs.append(Leg(f"h0_{number:02d}", "h0", packets, offset))
        offset += packets
    for name, harness, packets, actions in degraded:
        legs.append(Leg(name, harness, packets, offset, actions=actions))
        offset += packets
    return tuple(legs)


def split_policy_base_urls(raw: str | None) -> tuple[str, ...]:
    """The policy replicas a collection can pin legs onto.

    One URL is the historical case. A comma-separated list is how a four-GPU
    machine runs four vLLM copies of the same φ0 without a load balancer:
    collect assigns them round-robin and each probe process still sees a
    single `--policy-base-url`, which is all the sampler knows how to dial.
    """
    if not raw:
        return ()
    return tuple(part.strip().rstrip("/") for part in str(raw).split(",") if part.strip())


def policy_url_for_index(raw: str | None, index: int) -> str | None:
    urls = split_policy_base_urls(raw)
    if not urls:
        return None
    return urls[index % len(urls)]


def _policy_argv(args: Any, *, replica_index: int = 0) -> list[str]:
    """Forward the policy-sampler flags so every leg talks to the same φ0.

    Collect used to omit these and let the probe default to Tinker. A GPU
    collection that forgot to pass `--policy-backend openai` down would silently
    pay Tinker rates for every packet.

    `--policy-base-url` may list several replicas. The probe cannot parse that,
    so this picks one URL for this leg rather than forwarding the raw string.
    """
    argv: list[str] = []
    mapping = (
        ("policy_backend", "--policy-backend"),
        ("policy_base_url", "--policy-base-url"),
        ("policy_model", "--policy-model"),
        ("base_model", "--base-model"),
        ("model_path", "--model-path"),
        ("renderer", "--renderer"),
        ("temperature", "--temperature"),
        ("max_tokens", "--max-tokens"),
        ("max_context_tokens", "--max-context-tokens"),
        ("seed", "--seed"),
    )
    for dest, flag in mapping:
        value = getattr(args, dest, None)
        if dest == "policy_base_url":
            value = policy_url_for_index(value, replica_index)
        if value is None or value == "":
            continue
        argv.extend([flag, str(value)])
    return argv


async def run_leg(
    leg: Leg,
    args: Any,
    root: Path,
    gate: asyncio.Semaphore,
    *,
    replica_index: int = 0,
) -> dict[str, Any]:
    out_dir = leg.out_dir(root)
    command = [
        sys.executable,
        "-u",
        "-m",
        "duet.phase_e.probe",
        "--benchmark",
        args.benchmark,
        "--packets",
        str(leg.packets),
        "--k",
        str(args.k),
        "--editor-temperature",
        str(args.editor_temperature),
        "--concurrency",
        str(args.concurrency),
        "--batch-size",
        str(args.batch_size),
        "--batch-seed",
        str(COLLECTION_SEED),
        "--batch-offset",
        str(leg.offset),
        "--split",
        args.split,
        "--harness",
        leg.harness,
        "--actions",
        leg.actions,
        "--out",
        str(out_dir),
    ]
    command.extend(_policy_argv(args, replica_index=replica_index))
    async with gate:
        started = time.time()
        # Flushed, because this is the only progress a three-hour run shows
        # from the parent: piped stdout is block-buffered, and without this the
        # terminal stays empty until the last leg exits.
        print(
            f"  {leg.name:14s} start  ({leg.harness}, batches "
            f"{leg.offset}-{leg.offset + leg.packets - 1}, actions={leg.actions})",
            flush=True,
        )
        log_path = root / "logs" / f"{leg.name}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("w") as log:
            process = await asyncio.create_subprocess_exec(
                *command, stdout=log, stderr=asyncio.subprocess.STDOUT
            )
            code = await process.wait()
        elapsed = time.time() - started
    kept = 0
    candidates = out_dir / "sft_candidates.jsonl"
    if candidates.exists():
        kept = sum(1 for line in candidates.open() if line.strip())
    # The exit code cannot tell a crash from a verdict: the probe returns
    # non-zero on no-go too, and a two-packet leg is expected to reach one. The
    # probe writes its demonstrations as it goes and `report.json` only on a
    # clean finish, so that file is what says the leg ran every packet it was
    # given. A crashed leg keeps whatever it already paid for.
    complete = (out_dir / "report.json").exists()
    state = "done  " if complete else "PARTIAL"
    print(
        f"  {leg.name:14s} {state} {kept:3d} demonstrations, "
        f"{elapsed / 60:.1f} min (exit {code})",
        flush=True,
    )
    return {
        "leg": leg.name,
        "exit_code": code,
        "complete": complete,
        "kept": kept,
        "seconds": round(elapsed, 1),
    }


def merge(root: Path, plan: Sequence[Leg]) -> dict[str, Any]:
    """Concatenate every leg's demonstrations, and say what they cover.

    Every leg in the plan, not just the ones this invocation ran. `--only` is
    for resuming an interrupted collection, and a merge that covered only the
    resumed legs would quietly discard everything the earlier run paid for.
    """
    merged = root / "sft_candidates.jsonl"
    actions: Counter[str] = Counter()
    rewards: list[float] = []
    per_leg: Counter[str] = Counter()
    with merged.open("w") as out:
        for leg in plan:
            path = root / leg.name / "sft_candidates.jsonl"
            if not path.exists():
                continue
            for line in path.open():
                if not line.strip():
                    continue
                record = json.loads(line)
                record["leg"] = leg.name
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
                rewards.append(float(record.get("reward", 0.0)))
                per_leg[leg.name] += 1
                for action in _actions_of(record):
                    actions[action] += 1
    return {
        "total": len(rewards),
        "per_leg": dict(per_leg),
        "action_coverage": dict(actions),
        "reward_mean": round(sum(rewards) / len(rewards), 4) if rewards else 0.0,
        "path": str(merged),
    }


def _actions_of(record: dict[str, Any]) -> list[str]:
    import re

    match = re.search(r"<patch>(.*?)(?:</patch>|$)", record.get("response") or "", re.DOTALL)
    if not match:
        return []
    try:
        patch = json.loads(match.group(1))
    except json.JSONDecodeError:
        return []
    return [str(a.get("type")) for a in patch.get("actions", []) if isinstance(a, dict)]


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    # Three proposals per packet at temperature 0.5, which is two separate
    # decisions.
    #
    # k buys answers rather than situations: `train_sft` pairs into 165 batches
    # at |B|=16, and that is the ceiling on distinct prompts however high k
    # goes, so a larger k means the same 165 packets answered several ways.
    # Worth paying for regardless, because the `r(P) >= 0` filter selects -- at
    # k=1 a packet contributes its single draw or nothing, and one greedy pass
    # over ten packets reached no `delete_hook` at all, while three draws on one
    # of those same packets reached two.
    #
    # The temperature is a midpoint rather than a tuned value, because the
    # setting turned out not to matter over the range worth using. Four packets
    # sampled three ways at each end came out 12/12 legal at both, 9
    # behaviourally distinct patches out of 12 at temperature 0 against 8 at
    # 0.7, and `delete_hook` reached at both. The endpoint is not deterministic
    # at 0 either -- two samples of one packet came back with one `add_hook` and
    # with two -- so a group gets its variety without being asked. 0.5 sits
    # inside the measured range instead of on an edge of it.
    parser.add_argument("--k", type=int, default=3, help="patch candidates per packet")
    parser.add_argument(
        "--editor-temperature",
        type=float,
        default=0.5,
        help="teacher sampling temperature, passed to every leg",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--parallel", type=int, default=2, help="legs running at once")
    # Per leg, matching the probe's own default so a rerun of an already
    # recorded collection reproduces it. The number that matters is this times
    # `--parallel`, and it belongs against the slots the env service was started
    # with: one ALFWorld replica saturates its TextWorld lock at about 48
    # episodes in flight, and a second replica moves that to 96.
    parser.add_argument(
        "--concurrency",
        type=int,
        default=16,
        help="episodes in flight per leg; the total is this times --parallel",
    )
    add_benchmark_argument(parser)
    add_policy_arguments(parser)
    parser.add_argument("--split", default="train_sft")
    parser.add_argument(
        "--batches",
        type=int,
        default=0,
        help="paired batches to spend; 0 covers everything the split can pair",
    )
    parser.add_argument("--out", default=str(RUNS_ROOT / "coldstart"))
    parser.add_argument(
        "--packets-per-leg",
        type=int,
        default=0,
        help="cap every leg at this many packets, to rehearse the whole plan cheaply",
    )
    parser.add_argument("--only", default="", help="comma-separated leg names, for a partial rerun")
    parser.add_argument("--force", action="store_true", help="delete an existing output directory")
    parser.add_argument("--dry-run", action="store_true", help="print the plan and stop")
    args = parser.parse_args()

    bench = get_benchmark(args.benchmark)
    bench.check_split(args.split)
    tasks = bench.load_split(args.split)
    capacity = pool_capacity(len(tasks), args.batch_size)
    budget = args.batches or capacity
    if budget > capacity:
        raise SystemExit(
            f"{args.split} holds {len(tasks)} tasks, which pairs into {capacity} batches "
            f"of {args.batch_size}; asked for {budget}"
        )
    plan = plan_covering(budget, benchmark=bench.name, k=args.k)

    root = Path(args.out)
    legs = plan
    if args.only:
        wanted = {name.strip() for name in args.only.split(",") if name.strip()}
        legs = tuple(leg for leg in plan if leg.name in wanted)
        if not legs:
            raise SystemExit(f"no legs match {sorted(wanted)}; have {[leg.name for leg in plan]}")

    if args.packets_per_leg:
        # A rehearsal: every leg, every harness, every action whitelist, a
        # packet or two each. It keeps the plan's own offsets rather than
        # restarting at zero, so it exercises the arithmetic the real run
        # depends on and lands on the batches these legs would have opened with.
        legs = tuple(replace(leg, packets=min(args.packets_per_leg, leg.packets)) for leg in legs)

    packets = sum(leg.packets for leg in legs)
    proposals = packets * args.k
    episodes = packets * 2 * args.batch_size + proposals * 2 * args.batch_size
    # Two numbers, because they come apart under `--only` and a rehearsal: what
    # the plan would spend over its whole life, and what this invocation runs.
    covered = budget * 2 * args.batch_size
    spent = packets * 2 * args.batch_size
    replicas = split_policy_base_urls(getattr(args, "policy_base_url", None))
    print(
        f"{args.split}: {len(tasks)} tasks, {capacity} paired batches of {args.batch_size}\n"
        f"plan spends {budget} of them, covering {covered} tasks "
        f"({covered / len(tasks):.1%} of the split)\n"
        f"running {len(legs)} legs: {packets} packets x k={args.k} = {proposals} proposals "
        f"on {spent} tasks, about {episodes} episodes\n"
        f"{min(args.parallel, len(legs))} legs at once x {args.concurrency} episodes each = "
        f"{min(args.parallel, len(legs)) * args.concurrency} in flight; "
        f"check that against the env service's slots"
    )
    if replicas:
        print(
            f"policy replicas: {len(replicas)} "
            f"(round-robin over legs; probe still sees one URL)\n"
        )
    else:
        print()
    for index, leg in enumerate(legs):
        replica = policy_url_for_index(getattr(args, "policy_base_url", None), index)
        pinned = f"  policy={replica}" if replica else ""
        print(
            f"  {leg.name:14s} {leg.harness:20s} batches "
            f"{leg.offset:>3d}-{leg.offset + leg.packets - 1:<3d} "
            f"actions={leg.actions}{pinned}"
        )
    print()
    if args.dry_run:
        return 0

    if root.exists() and args.force:
        shutil.rmtree(root)
    root.mkdir(parents=True, exist_ok=True)

    gate = asyncio.Semaphore(args.parallel)
    started = time.time()
    results = await asyncio.gather(
        *(
            run_leg(leg, args, root, gate, replica_index=index)
            for index, leg in enumerate(legs)
        )
    )
    summary = merge(root, plan)
    summary["legs"] = list(results)
    summary["minutes"] = round((time.time() - started) / 60, 1)
    summary["config"] = {
        "benchmark": bench.name,
        "k": args.k,
        "editor_temperature": args.editor_temperature,
        "batch_size": args.batch_size,
        "packets": packets,
        "split": args.split,
        "batch_seed": COLLECTION_SEED,
        "batches": budget,
        "split_capacity": capacity,
        "tasks_spent": spent,
        "policy_replicas": list(replicas),
    }
    (root / "report.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    print(f"\n{summary['total']} demonstrations in {summary['minutes']:.0f} min")
    print(f"  per leg          {summary['per_leg']}")
    print(f"  action coverage  {summary['action_coverage']}")
    print(f"  mean r(P)        {summary['reward_mean']:+.4f}")
    missing = {"add_hook", "replace_hook", "delete_hook", "set_param"} - set(summary["action_coverage"])
    if missing:
        print(f"  still uncovered  {sorted(missing)}")
    print(f"\nwrote {summary['path']}")

    # Loud and non-zero. A leg that died holds a partial corpus that merges
    # cleanly, so the run looks finished and only the demonstration count is
    # short -- with no record of why. Rerunning names the legs: `--only` puts
    # each one back on the batches the plan always assigned it.
    incomplete = [result["leg"] for result in results if not result["complete"]]
    if incomplete:
        print(f"\n{len(incomplete)} leg(s) did not finish: {', '.join(incomplete)}")
        print(f"resume with --only {','.join(incomplete)}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))

"""Would the same group rank the same way if it were scored again?

Phase-E's gradient comes from the *ranking* of a packet's $K$ patches, not from
any one reward's magnitude: `group_advantages` centres and scales the rewards
within the group, so whatever the group shares -- the baseline rerun, the
batch's difficulty -- drops out, and what remains is the ordering. The question
that decides whether the phase can learn is therefore narrow: how much of that
ordering is the patches, and how much is the rollout noise of the batch?

The clean way to ask is to score every patch twice on the *same* paired batch and
correlate. Two independent measurements of one patch differ only by rollout
noise, so their correlation across patches is the reliability

    reliability = Var(true effect) / (Var(true effect) + Var(noise))

and `sqrt(reliability)` is the correlation between a single measured reward and
the effect it is trying to measure. No variance algebra is involved: the
replicates measure the noise directly, which is the point of running them rather
than predicting them from $\\sigma_w$ and $|B|$.

Illegal patches are excluded. They score zero by schema check without any
rollout, so they are perfectly reproducible and would inflate the reliability
while saying nothing about the batch's power to separate patches that ran.

    python -m duet.phase_e.reliability --packets 3 --k 6 --replicates 2 \
        --editor-backend tinker --editor-model-path tinker://...

Needs the env service up. Writes runs/reliability-<stamp>/report.json.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import itertools
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, variance
from typing import Any, Sequence

from duet.config import EDITOR_MODEL, RUNS_ROOT, claim_output_dir
from duet.envs.registry import get_benchmark
from duet.harness.spec import HarnessSpec
from duet.phase_e.batches import PairedBatch, make_paired_batches
from duet.phase_e.editor import (
    EditorConfig,
    OpenAICompatEditor,
    Proposal,
    TinkerEditor,
    TinkerEditorConfig,
)
from duet.phase_e.packet import assert_packet_boundary, build_packet
from duet.phase_e.prompt import build_messages
from duet.phase_e.reward import (
    BaselineCache,
    PatchScore,
    RolloutSettings,
    score_patch,
)
from duet.phase_e.score import (
    add_scoring_arguments,
    allowed_actions_from,
    cost_block,
    load_harness,
)
from duet.rollout.policy import (
    add_policy_arguments,
    build_policy_sampler,
    policy_config_from_args,
)


def pearson(left: Sequence[float], right: Sequence[float]) -> float:
    """Correlation, returning 0.0 when either side never moves."""
    if len(left) != len(right) or len(left) < 2:
        return 0.0
    mean_left, mean_right = mean(left), mean(right)
    dl = [x - mean_left for x in left]
    dr = [y - mean_right for y in right]
    denominator = math.sqrt(sum(x * x for x in dl) * sum(y * y for y in dr))
    if denominator == 0.0:
        return 0.0
    return sum(x * y for x, y in zip(dl, dr)) / denominator


def kendall_tau(left: Sequence[float], right: Sequence[float]) -> float:
    """Rank agreement over one group, tie-aware (tau-b).

    Reported alongside the correlation because GRPO consumes an ordering: tau is
    the quantity that says how much of that ordering survives a rerun.
    """
    n = len(left)
    if n != len(right) or n < 2:
        return 0.0
    concordant = discordant = tied_left = tied_right = 0
    for i, j in itertools.combinations(range(n), 2):
        a, b = left[i] - left[j], right[i] - right[j]
        if a == 0.0 and b == 0.0:
            continue
        if a == 0.0:
            tied_left += 1
        elif b == 0.0:
            tied_right += 1
        elif (a > 0) == (b > 0):
            concordant += 1
        else:
            discordant += 1
    pairs_left = concordant + discordant + tied_right
    pairs_right = concordant + discordant + tied_left
    if pairs_left == 0 or pairs_right == 0:
        return 0.0
    return (concordant - discordant) / math.sqrt(pairs_left * pairs_right)


def centre(values: Sequence[float]) -> list[float]:
    """Deviations from the group mean -- what GRPO's advantage is built from."""
    if not values:
        return []
    average = mean(values)
    return [value - average for value in values]


def reliability_of(groups: Sequence[Sequence[Sequence[float]]]) -> dict[str, Any]:
    """Test-retest reliability of the within-group ranking.

    `groups[i][k][r]` is packet `i`'s patch `k` scored on replicate `r`. Groups
    with fewer than two patches carry no ordering and are dropped; so are patches
    missing a replicate.

    Centring happens *within a replicate* before pooling, because that is where
    the shared baseline and the batch's difficulty cancel. Pooling raw rewards
    instead would let the between-packet spread -- which GRPO never sees -- carry
    the correlation and report a reliability the gradient does not enjoy.
    """
    usable = [g for g in groups if len(g) >= 2 and all(len(p) >= 2 for p in g)]
    if not usable:
        return {
            "groups": 0,
            "patches": 0,
            "replicates": 0,
            "reliability": 0.0,
            "signal_correlation": 0.0,
            "sigma_noise": 0.0,
            "sigma_effect": 0.0,
            "top1_agreement": 0.0,
            "kendall_tau": 0.0,
        }

    replicates = min(len(patch) for group in usable for patch in group)
    # One column of centred rewards per replicate, pooled over every group.
    columns: list[list[float]] = [[] for _ in range(replicates)]
    for group in usable:
        for index in range(replicates):
            for deviation in centre([patch[index] for patch in group]):
                columns[index].append(deviation)

    correlations = [
        pearson(columns[a], columns[b]) for a, b in itertools.combinations(range(replicates), 2)
    ]
    reliability = mean(correlations) if correlations else 0.0

    # The noise the replicates measure directly, with no reliance on sigma_w.
    per_patch = [patch[:replicates] for group in usable for patch in group]
    sigma_noise = math.sqrt(mean(variance(row) for row in per_patch)) if per_patch else 0.0
    # Spread of the replicate-averaged deviations, less what noise contributes to it.
    averaged = [mean(column) for column in zip(*columns)]
    spread = variance(averaged) if len(averaged) > 1 else 0.0
    sigma_effect = math.sqrt(max(spread - sigma_noise**2 / replicates, 0.0))

    agreements = []
    taus = []
    for group in usable:
        first = [patch[0] for patch in group]
        for index in range(1, replicates):
            other = [patch[index] for patch in group]
            best_first = max(range(len(first)), key=lambda k: first[k])
            best_other = max(range(len(other)), key=lambda k: other[k])
            agreements.append(1.0 if best_first == best_other else 0.0)
            taus.append(kendall_tau(first, other))

    return {
        "groups": len(usable),
        "patches": sum(len(group) for group in usable),
        "replicates": replicates,
        "reliability": round(reliability, 4),
        # Correlation between one measured reward and the effect it estimates.
        "signal_correlation": round(math.sqrt(max(reliability, 0.0)), 4),
        "sigma_noise": round(sigma_noise, 4),
        "sigma_effect": round(sigma_effect, 4),
        # Whether a rerun would crown the same patch, which is what the
        # persistent-patch selection at step 15 depends on.
        "top1_agreement": round(mean(agreements), 4) if agreements else 0.0,
        "kendall_tau": round(mean(taus), 4) if taus else 0.0,
    }


def predicted_noise(sigma_w: float, batch_size: int, alpha: float) -> float:
    """What the variance formula expects the replicates to measure.

    `reward = alpha * delta_evidence + (1 - alpha) * delta_transfer`, and within a
    group the shared baseline cancels, leaving only the patched halves:

        Var = (alpha^2 + (1 - alpha)^2) * sigma_w^2 / |B|

    Printing it next to the measured value is the check that the calibration and
    this run are describing the same quantity.
    """
    if batch_size <= 0:
        return 0.0
    return math.sqrt((alpha**2 + (1.0 - alpha) ** 2) * sigma_w**2 / batch_size)


def format_reliability(report: dict[str, Any]) -> str:
    stats = report["reliability"]
    config = report["config"]
    lines = [
        f"{report['label']}: {stats['groups']} groups x "
        f"{stats['patches'] // max(stats['groups'], 1)} patches x "
        f"{stats['replicates']} replicates",
        "",
        "what a rerun of the same group reproduces",
        f"  reliability             {stats['reliability']:.4f}",
        f"  corr(measured, true)    {stats['signal_correlation']:.4f}",
        f"  same patch ranked first {stats['top1_agreement']:.1%} of groups",
        f"  Kendall tau of ordering {stats['kendall_tau']:+.4f}",
        "",
        "variance, measured rather than predicted",
        f"  sigma_noise (replicates)  {stats['sigma_noise']:.4f}",
        f"  sigma_effect (patches)    {stats['sigma_effect']:.4f}",
    ]
    predicted = report.get("predicted_sigma_noise")
    if predicted is not None:
        lines.append(
            f"  sigma_noise predicted     {predicted:.4f}  "
            f"(sigma_w={config['sigma_w']:.4f}, |B|={config['batch_size']}, "
            f"alpha={config['alpha']})"
        )
    lines += [
        "",
        f"legal patches scored {report['legal']}/{report['proposed']}; "
        f"illegal ones are excluded, being reproducible without any rollout",
    ]
    return "\n".join(lines)


async def build_editor(args: Any):
    if args.editor_backend == "tinker":
        return await TinkerEditor.create(
            TinkerEditorConfig(
                model_path=args.editor_model_path or "",
                base_model=args.base_model,
                renderer_name=args.editor_renderer or EDITOR_MODEL.renderer_name,
                temperature=args.editor_temperature,
                max_tokens=args.editor_max_tokens,
                max_concurrency=args.editor_concurrency,
            )
        )
    return OpenAICompatEditor(
        EditorConfig.from_env(
            model=args.editor_model,
            temperature=args.editor_temperature,
            max_tokens=args.editor_max_tokens,
            max_concurrency=args.editor_concurrency,
        )
    )


async def score_group(
    batch: PairedBatch,
    spec: HarnessSpec,
    settings: RolloutSettings,
    editor: Any,
    cache: BaselineCache,
    *,
    k: int,
    replicates: int,
    alpha: float,
    allowed_actions: frozenset[str] | None,
    packet_kwargs: dict[str, Any],
    on_score: Any = None,
) -> dict[str, Any]:
    """One packet's $K$ patches, each scored `replicates` times on the same batch.

    The baseline is fetched once and cached, so every replicate of every patch is
    compared against the same unpatched numbers. That is deliberate: a shared
    baseline is what Phase-E itself does, and it cancels in the centring, so
    rerunning it would only add cost and noise the gradient never sees.
    """
    kept: dict[str, list] = {}
    await cache.get(batch, spec, keep=lambda name, rows: kept.setdefault(name, rows))
    packet = build_packet(kept["evidence"], batch_index=batch.index, **packet_kwargs)
    assert_packet_boundary(packet.to_dict())

    messages = build_messages(packet, spec, allowed_actions=allowed_actions)
    proposals: list[Proposal] = await editor.propose(messages, k=k)

    scored: list[dict[str, Any]] = []
    for proposal in proposals:
        if proposal.patch is None:
            continue
        runs: list[PatchScore] = []
        for index in range(replicates):
            score = await score_patch(
                proposal.patch,
                spec,
                batch,
                settings,
                baseline=cache,
                alpha=alpha,
                allowed_actions=allowed_actions,
            )
            runs.append(score)
            if on_score is not None:
                on_score(batch, proposal, index, score)
            if not score.ok:
                break
        if all(run.ok and run.complete for run in runs) and len(runs) == replicates:
            scored.append(
                {
                    "patch_id": proposal.patch.patch_id,
                    "action_types": list(proposal.patch.action_types()),
                    "rewards": [round(run.reward, 6) for run in runs],
                    "delta_evidence": [round(run.delta_evidence or 0.0, 6) for run in runs],
                    "delta_transfer": [round(run.delta_transfer or 0.0, 6) for run in runs],
                }
            )
    return {"batch_index": batch.index, "proposed": len(proposals), "patches": scored}


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packets", type=int, default=3, help="paired batches, one group each")
    parser.add_argument("--k", type=int, default=6, help="patches sampled per packet")
    parser.add_argument(
        "--replicates",
        type=int,
        default=2,
        help="times each patch is scored on the same batch; 2 is enough for a correlation",
    )
    add_scoring_arguments(parser)
    add_policy_arguments(parser)
    parser.add_argument("--editor-backend", choices=["openai", "tinker"], default="tinker")
    parser.add_argument("--editor-model", default=None)
    parser.add_argument("--editor-model-path", default=None)
    parser.add_argument("--editor-renderer", default=None)
    parser.add_argument("--editor-temperature", type=float, default=1.0)
    parser.add_argument("--editor-max-tokens", type=int, default=4096)
    parser.add_argument("--editor-concurrency", type=int, default=4)
    parser.add_argument("--max-traces", type=int, default=8)
    parser.add_argument("--max-packet-tokens", type=int, default=6000)
    parser.add_argument(
        "--sigma-w",
        type=float,
        default=0.2503,
        help="the calibrated within-task sigma, to print the predicted noise beside the measured one",
    )
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    args.batches = args.packets

    if args.replicates < 2:
        print("--replicates must be at least 2; one measurement cannot be correlated with itself")
        return 2
    if args.seed is not None:
        print(
            f"--seed {args.seed} pins the sampler, which would make the replicates identical "
            "and report a reliability of 1.0 regardless of the batch. Run this without it."
        )
        return 2

    spec = load_harness(args.harness, args.benchmark)
    allowed = allowed_actions_from(args)
    bench = get_benchmark(args.benchmark)
    bench.check_split(args.split)
    batches = make_paired_batches(
        bench.load_split(args.split),
        batch_size=args.batch_size,
        count=args.packets,
        seed=args.batch_seed,
        offset=args.batch_offset,
    )

    editor = await build_editor(args)
    config = policy_config_from_args(args)
    sampler, token_counter = await build_policy_sampler(config, max_concurrency=args.concurrency)
    settings = RolloutSettings(
        env=None,
        sampler=sampler,
        concurrency=args.concurrency,
        token_counter=token_counter,
        max_context_tokens=config.max_context_tokens,
    )

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    out_dir = Path(args.out) if args.out else RUNS_ROOT / f"reliability-{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)
    lock = claim_output_dir(out_dir)  # noqa: F841 - the lock lives as long as this handle

    episodes = args.packets * 2 * args.batch_size * (1 + args.k * args.replicates)
    print(f"reliability: {args.packets} packets x {args.k} patches x {args.replicates} replicates")
    print(f"  editor {editor.config.describe()}")
    print(f"  harness {spec.name} ({spec.fingerprint()}), |B|={args.batch_size}, alpha={args.alpha}")
    print(f"  up to {episodes} episodes, writing to {out_dir}\n")

    started = time.perf_counter()

    def on_score(batch: PairedBatch, proposal: Proposal, index: int, score: PatchScore) -> None:
        elapsed = time.perf_counter() - started
        detail = f"r={score.reward:+.4f}" if score.ok else f"illegal: {score.reason[:60]}"
        print(
            f"  packet {batch.index} patch {proposal.index} rep {index} {detail}  [{elapsed:.0f}s]",
            flush=True,
        )

    packet_kwargs = {"max_traces": args.max_traces, "max_tokens": args.max_packet_tokens}
    rows: list[dict[str, Any]] = []
    with contextlib.ExitStack() as files:
        (out_dir / "report.json").unlink(missing_ok=True)
        groups_out = files.enter_context((out_dir / "groups.jsonl").open("w"))
        async with bench.open_client() as env:
            await env.health()
            settings.env = env
            cache = BaselineCache(settings)
            for batch in batches:
                row = await score_group(
                    batch,
                    spec,
                    settings,
                    editor,
                    cache,
                    k=args.k,
                    replicates=args.replicates,
                    alpha=args.alpha,
                    allowed_actions=allowed,
                    packet_kwargs=packet_kwargs,
                    on_score=on_score,
                )
                rows.append(row)
                groups_out.write(json.dumps(row, ensure_ascii=False) + "\n")
                groups_out.flush()
    wall = time.perf_counter() - started

    stats = reliability_of([[p["rewards"] for p in row["patches"]] for row in rows])
    ran = sum(len(row["patches"]) for row in rows) * args.replicates + cache.reruns
    report = {
        "label": f"Phase-E reward reliability under (phi0, {spec.name}) on {args.split}",
        "harness": {"name": spec.name, "fingerprint": spec.fingerprint()},
        "reliability": stats,
        "predicted_sigma_noise": round(
            predicted_noise(args.sigma_w, args.batch_size, args.alpha), 4
        ),
        "proposed": sum(row["proposed"] for row in rows),
        "legal": sum(len(row["patches"]) for row in rows),
        "groups": rows,
        "cost": {
            **cost_block(sampler, wall, ran * 2 * args.batch_size),
            "baseline_reruns": cache.reruns,
            "baseline_hits": cache.hits,
        },
        "config": {
            "benchmark": bench.name,
            "packets": args.packets,
            "k": args.k,
            "replicates": args.replicates,
            "batch_size": args.batch_size,
            "alpha": args.alpha,
            "split": args.split,
            "batch_seed": args.batch_seed,
            "batch_offset": args.batch_offset,
            "sigma_w": args.sigma_w,
            "editor": editor.config.describe(),
            "policy": config.to_dict(),
        },
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print("\n" + format_reliability(report))
    print(f"\nwrote {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))

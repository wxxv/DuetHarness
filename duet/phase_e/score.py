"""Score patches against paired batches, and report the distribution.

    python -m duet.phase_e.score --patches all --batch-size 16 --batches 2
    python -m duet.phase_e.score --patches mine.json --batch-size 16

With `--patches all` this runs the hand-written reference patches, which is both
the end-to-end check on the reward path and the control the editor is measured
against. The probe imports the same summarising functions, so a teacher's numbers
and these are computed identically.

Reads a single patch's $\\Delta$ as a ranking, not a measurement: at $|B|=16$ the
noise floor on one patch is around 0.12 shaped (see `calibrate.py`), so what
carries information is the distribution over patches and batches.

Needs the env service up.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median, pstdev
from typing import Any, Callable, Iterable, Sequence

from duet.config import (
    RUNS_ROOT,
    TINKER_PRICE_CACHED_PROMPT_PER_MTOK,
    TINKER_PRICE_COMPLETION_PER_MTOK,
    TINKER_PRICE_PROMPT_PER_MTOK,
)
from duet.envs.registry import DEFAULT_BENCHMARK, add_benchmark_argument, get_benchmark
from duet.eval.report import TokenPrices
from duet.harness.h0 import empty_harness, initial_harness
from duet.harness.patch import ALL_ACTIONS, Patch
from duet.harness.spec import HarnessSpec
from duet.phase_e.batches import PairedBatch, make_paired_batches
from duet.phase_e.degraded import load_degraded
from duet.phase_e.reference import load_reference
from duet.phase_e.reward import (
    DEFAULT_ALPHA,
    BaselineCache,
    PatchScore,
    RolloutSettings,
    score_patch,
)
from duet.rollout.policy import add_policy_arguments, build_policy_sampler, policy_config_from_args


def load_harness(source: str, benchmark: str = DEFAULT_BENCHMARK) -> HarnessSpec:
    """A harness from a sentinel name or a path.

    `benchmark` only resolves the sentinels, which name a harness without saying
    which environment's version of it is wanted. A spec read from a file already
    carries its own, and disagreeing with it would silently run one benchmark's
    hooks against another's action language -- so that is refused here, where the
    message can name both paths, rather than several layers down in `Episode`.
    """
    if source in ("", "h0"):
        return initial_harness(benchmark)
    if source == "empty":
        return empty_harness(benchmark)
    if source.startswith("degraded:"):
        spec = load_degraded(source.split(":", 1)[1], benchmark)
    else:
        spec = HarnessSpec.from_json(Path(source).read_text())
    if spec.benchmark != benchmark:
        raise ValueError(
            f"harness {source!r} is for benchmark {spec.benchmark!r}, but "
            f"{benchmark!r} was requested"
        )
    return spec


def load_patches(source: str) -> list[Patch]:
    """`'all'` or a reference selection, or a path to a patch JSON (or JSONL)."""
    path = Path(source)
    if not path.exists():
        return load_reference(source)
    text = path.read_text().strip()
    if path.suffix == ".jsonl":
        return [
            Patch.from_dict(json.loads(line), patch_id=f"{path.stem}-{index}")
            for index, line in enumerate(text.splitlines())
            if line.strip()
        ]
    return [Patch.from_json(text, patch_id=path.stem)]


async def score_over_batches(
    patches: Sequence[Patch],
    base: HarnessSpec,
    batches: Sequence[PairedBatch],
    settings: RolloutSettings,
    *,
    alpha: float = DEFAULT_ALPHA,
    allowed_actions: Iterable[str] | None = None,
    on_score: Callable[[PairedBatch, PatchScore], None] | None = None,
) -> list[dict[str, Any]]:
    """Every patch against every batch, one shared baseline rerun per batch."""
    cache = BaselineCache(settings)
    rows: list[dict[str, Any]] = []
    for batch in batches:
        scores: list[PatchScore] = []
        for patch in patches:
            score = await score_patch(
                patch,
                base,
                batch,
                settings,
                baseline=cache,
                alpha=alpha,
                allowed_actions=allowed_actions,
            )
            scores.append(score)
            if on_score is not None:
                on_score(batch, score)
        baseline = cache.peek(batch, base)
        rows.append(
            {
                "batch": batch.to_dict(),
                "baseline": baseline.to_dict() if baseline else None,
                "scores": scores,
            }
        )
    return rows


def _spread(values: list[float]) -> dict[str, float]:
    if not values:
        return {"n": 0, "mean": 0.0, "median": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
    return {
        "n": len(values),
        "mean": round(mean(values), 4),
        "median": round(median(values), 4),
        "std": round(pstdev(values), 4) if len(values) > 1 else 0.0,
        "min": round(min(values), 4),
        "max": round(max(values), 4),
    }


def delta_statistics(scores: Sequence[PatchScore]) -> dict[str, Any]:
    """The aggregate a probe's verdict rests on.

    Legality is counted over every patch offered, the deltas only over those that
    were actually evaluated: averaging an illegal patch's zero into the gain would
    conflate "the editor writes broken JSON" with "the editor writes patches that
    do not help", and those two failures call for entirely different fixes.
    """
    if not scores:
        return {"offered": 0}
    legal = [s for s in scores if s.ok]
    scored = [s for s in legal if s.complete]
    evidence = [s.delta_evidence for s in scored if s.delta_evidence is not None]
    transfer = [s.delta_transfer for s in scored if s.delta_transfer is not None]
    rewards = [s.reward for s in scored]
    transitions = {"fixed": 0, "kept": 0, "regressed": 0, "still_failing": 0}
    for score in scored:
        for key, value in score.transitions.items():
            transitions[key] += value

    return {
        "offered": len(scores),
        "legal": len(legal),
        "legal_rate": round(len(legal) / len(scores), 4),
        "evaluated": len(scored),
        "incomplete": len(legal) - len(scored),
        "delta_evidence": _spread(evidence),
        "delta_transfer": _spread(transfer),
        "reward": _spread(rewards),
        "positive_evidence_rate": (
            round(sum(1 for v in evidence if v > 0) / len(evidence), 4) if evidence else 0.0
        ),
        "positive_transfer_rate": (
            round(sum(1 for v in transfer if v > 0) / len(transfer), 4) if transfer else 0.0
        ),
        "positive_reward_rate": (
            round(sum(1 for v in rewards if v > 0) / len(rewards), 4) if rewards else 0.0
        ),
        "transitions": transitions,
        "rejections": _rejection_counts(scores),
    }


def _rejection_counts(scores: Sequence[PatchScore]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for score in scores:
        if score.ok:
            continue
        # The reason carries an action index; the family is what is actionable.
        family = score.reason.split(":", 1)[-1].strip() or "unknown"
        counts[family] = counts.get(family, 0) + 1
    return dict(sorted(counts.items(), key=lambda item: -item[1]))


def per_patch_summary(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """One line per distinct patch, averaged over the batches it was run on."""
    by_id: dict[str, list[PatchScore]] = {}
    for row in rows:
        for score in row["scores"]:
            by_id.setdefault(score.patch_id, []).append(score)
    summary = []
    for patch_id, scores in by_id.items():
        stats = delta_statistics(scores)
        summary.append(
            {
                "patch_id": patch_id,
                "batches": len(scores),
                "legal_rate": stats["legal_rate"],
                "reward_mean": stats["reward"]["mean"],
                "delta_evidence_mean": stats["delta_evidence"]["mean"],
                "delta_transfer_mean": stats["delta_transfer"]["mean"],
                "transitions": stats["transitions"],
                "reason": next((s.reason for s in scores if not s.ok), ""),
            }
        )
    return sorted(summary, key=lambda item: -item["reward_mean"])


def flatten_scores(rows: Sequence[dict[str, Any]]) -> list[PatchScore]:
    return [score for row in rows for score in row["scores"]]


def format_scores(report: dict[str, Any]) -> str:
    stats = report["overall"]
    lines = [
        f"{report['label']}: {stats['offered']} patch evaluations "
        f"over {report['config']['batches']} batches of {report['config']['batch_size']}",
        "",
        f"  legal            {stats['legal']}/{stats['offered']} ({stats['legal_rate']:.0%})",
        f"  evaluated        {stats['evaluated']}  (incomplete {stats['incomplete']})",
        "",
        f"  {'':<18}{'mean':>9}{'median':>9}{'std':>9}{'min':>9}{'max':>9}{'>0':>8}",
    ]
    for name, key, rate in (
        ("delta evidence", "delta_evidence", "positive_evidence_rate"),
        ("delta transfer", "delta_transfer", "positive_transfer_rate"),
        ("reward r(P)", "reward", "positive_reward_rate"),
    ):
        block = stats[key]
        lines.append(
            f"  {name:<18}{block['mean']:>9.4f}{block['median']:>9.4f}{block['std']:>9.4f}"
            f"{block['min']:>9.4f}{block['max']:>9.4f}{stats[rate]:>7.0%}"
        )
    transitions = stats["transitions"]
    lines += [
        "",
        "  task transitions on evidence batches "
        f"(fixed {transitions['fixed']}, kept {transitions['kept']}, "
        f"regressed {transitions['regressed']}, still failing {transitions['still_failing']})",
    ]
    if stats["rejections"]:
        lines += ["", "  rejections"]
        for reason, count in stats["rejections"].items():
            lines.append(f"    {count:>3}  {reason[:100]}")

    lines += ["", "per patch", "", f"  {'patch':<24}{'r(P)':>9}{'D_evid':>9}{'D_xfer':>9}  transitions"]
    for row in report["per_patch"]:
        transitions = row["transitions"]
        detail = (
            f"+{transitions['fixed']} / -{transitions['regressed']}"
            if row["legal_rate"]
            else row["reason"][:60]
        )
        lines.append(
            f"  {row['patch_id']:<24}{row['reward_mean']:>9.4f}"
            f"{row['delta_evidence_mean']:>9.4f}{row['delta_transfer_mean']:>9.4f}  {detail}"
        )
    noise = report.get("noise_floor")
    if noise:
        lines += [
            "",
            f"noise floor at |B|={report['config']['batch_size']}: a single patch's delta "
            f"carries +/-{noise['single_patch_2sigma']:.4f} at 2 sigma, the mean over all "
            f"{stats['evaluated']} evaluations +/-{noise['mean_2sigma']:.4f}",
        ]
    return "\n".join(lines)


def noise_floor(sigma_w: float, batch_size: int, evaluations: int, batches: int) -> dict[str, float]:
    """Translate the calibrated $\\sigma_w$ into bars for this run's shape."""
    import math

    if sigma_w <= 0 or batch_size <= 0:
        return {}
    single = sigma_w / math.sqrt(batch_size)
    # Baselines are shared per batch, so the mean has only `batches` independent
    # baseline draws however many patches were scored against them.
    per_patch = sigma_w**2 / (batch_size * max(1, evaluations))
    per_baseline = sigma_w**2 / (batch_size * max(1, batches))
    return {
        "sigma_w": round(sigma_w, 4),
        "single_patch_2sigma": round(2 * single, 4),
        "mean_2sigma": round(2 * math.sqrt(per_patch + per_baseline), 4),
    }


def _read_sigma(path: Path | None) -> float:
    if path is None or not path.exists():
        return 0.0
    return float(json.loads(path.read_text()).get("within_task", {}).get("sigma") or 0.0)


def add_scoring_arguments(parser: argparse.ArgumentParser) -> None:
    add_benchmark_argument(parser)
    parser.add_argument("--split", default="train_sft")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--batches", type=int, default=2, help="paired batches to run")
    parser.add_argument("--batch-seed", type=int, default=20260603)
    parser.add_argument(
        "--batch-offset",
        type=int,
        default=0,
        help="skip this many batches of the shuffle, so parallel legs divide a split",
    )
    parser.add_argument(
        "--harness",
        default="h0",
        help="'h0', 'empty', 'degraded:<name>', or a path to a harness JSON",
    )
    parser.add_argument("--alpha", type=float, default=DEFAULT_ALPHA)
    parser.add_argument(
        "--actions",
        default="all",
        help="comma-separated patch action whitelist for the ablation; 'all' by default",
    )
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument(
        "--calibration",
        default=str(RUNS_ROOT / "calibration_sft24" / "report.json"),
        help="calibration report to read sigma_w from, for the noise floor",
    )


def allowed_actions_from(args: argparse.Namespace) -> frozenset[str] | None:
    if args.actions in ("all", ""):
        return None
    chosen = frozenset(name.strip() for name in args.actions.split(",") if name.strip())
    unknown = chosen - ALL_ACTIONS
    if unknown:
        raise SystemExit(f"unknown patch actions {sorted(unknown)}; have {sorted(ALL_ACTIONS)}")
    return chosen


def cost_block(sampler: Any, wall: float, episodes: int) -> dict[str, Any]:
    usage = sampler.usage() if hasattr(sampler, "usage") else {}
    prices = TokenPrices(
        prompt_per_mtok=TINKER_PRICE_PROMPT_PER_MTOK,
        cached_prompt_per_mtok=TINKER_PRICE_CACHED_PROMPT_PER_MTOK,
        completion_per_mtok=TINKER_PRICE_COMPLETION_PER_MTOK,
    )
    total = prices.cost(
        int(usage.get("prompt_tokens") or 0),
        int(usage.get("cached_prompt_tokens") or 0),
        int(usage.get("completion_tokens") or 0),
    )
    return {
        "wall_seconds": round(wall, 1),
        "episodes": episodes,
        "wall_seconds_per_episode": round(wall / episodes, 2) if episodes else 0.0,
        "usd_total": round(total, 4),
        "usd_per_episode": round(total / episodes, 6) if episodes else 0.0,
        "sampler_usage": usage,
    }


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patches", default="all", help="'all', reference names, or a JSON path")
    add_scoring_arguments(parser)
    add_policy_arguments(parser)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    base = load_harness(args.harness, args.benchmark)
    patches = load_patches(args.patches)
    allowed = allowed_actions_from(args)
    bench = get_benchmark(args.benchmark)
    bench.check_split(args.split)
    tasks = bench.load_split(args.split)
    batches = make_paired_batches(
        tasks,
        batch_size=args.batch_size,
        count=args.batches,
        seed=args.batch_seed,
        offset=args.batch_offset,
    )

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
    out_dir = Path(args.out) if args.out else RUNS_ROOT / f"score-{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)

    label = f"r(P) for {len(patches)} patches over {base.name}"
    planned = args.batches * 2 * args.batch_size * (1 + len(patches))
    print(f"{label}\n  {args.batches} batches x {args.batch_size} tasks, {len(patches)} patches")
    print(f"  {planned} episodes planned, writing to {out_dir}\n")

    started = time.perf_counter()

    def progress(batch: PairedBatch, score: PatchScore) -> None:
        elapsed = time.perf_counter() - started
        if score.ok:
            detail = (
                f"r={score.reward:+.4f}  D_evid={score.delta_evidence:+.4f}  "
                f"D_xfer={score.delta_transfer:+.4f}"
            )
        else:
            detail = f"illegal: {score.reason[:70]}"
        print(f"  batch {batch.index}  {score.patch_id:<24} {detail}  [{elapsed:.0f}s]", flush=True)

    async with bench.open_client() as env:
        await env.health()
        settings.env = env
        rows = await score_over_batches(
            patches,
            base,
            batches,
            settings,
            alpha=args.alpha,
            allowed_actions=allowed,
            on_score=progress,
        )
    wall = time.perf_counter() - started

    scores = flatten_scores(rows)
    overall = delta_statistics(scores)
    episodes = 2 * args.batch_size * (args.batches + sum(1 for s in scores if s.ok))
    report = {
        "label": label,
        "harness": {"name": base.name, "fingerprint": base.fingerprint()},
        "overall": overall,
        "per_patch": per_patch_summary(rows),
        "noise_floor": noise_floor(
            _read_sigma(Path(args.calibration) if args.calibration else None),
            args.batch_size,
            overall.get("evaluated", 0),
            args.batches,
        ),
        "cost": cost_block(sampler, wall, episodes),
        "config": {
            "benchmark": bench.name,
            "patches": args.patches,
            "split": args.split,
            "batch_size": args.batch_size,
            "batches": args.batches,
            "batch_seed": args.batch_seed,
            "alpha": args.alpha,
            "actions": args.actions,
            "policy": config.to_dict(),
            "concurrency": args.concurrency,
        },
        "batches": [
            {
                "batch": row["batch"],
                "baseline": row["baseline"],
                "scores": [score.to_dict() for score in row["scores"]],
            }
            for row in rows
        ],
    }

    (out_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    with (out_dir / "patches.jsonl").open("w") as handle:
        for patch in patches:
            handle.write(json.dumps({"patch_id": patch.patch_id, **patch.to_dict()}, ensure_ascii=False) + "\n")

    print("\n" + format_scores(report))
    print(f"\nwrote {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))

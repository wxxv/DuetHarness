"""Run the whole Phase-E chain once with a teacher, and decide whether to build on it.

    python -m duet.phase_e.probe --packets 8 --k 4 --batch-size 16

For each paired batch: rerun it unpatched, compress the evidence into a packet,
ask the editor for $K$ patches, score each against the shared baseline, and
normalise the group the way GRPO will. Nothing is trained. What comes out is an
answer to the question the whole method rests on -- *can an editor read a batch of
failures and write a patch that measurably helps?* -- plus the cold-start
demonstrations section 3.3 asks for.

The verdict deliberately does not hang on the mean $\\Delta$ alone. At the batch
sizes this is affordable at, the mean is barely outside its own noise even when
the patches are real (the hand-written controls in `reference.py` land around
+0.03 to +0.06). So the report also runs a sign test over the patches, which asks
only whether gains outnumber losses and does not care how large either is, and
compares the teacher against those controls.

Needs the env service up, and `DUET_EDITOR_*` in `.env`.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import math
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from duet.config import EDITOR_MODEL, RUNS_ROOT, claim_output_dir
from duet.envs.registry import get_benchmark
from duet.phase_e.batches import PairedBatch, make_paired_batches
from duet.phase_e.editor import (
    EditorConfig,
    OpenAICompatEditor,
    Proposal,
    TinkerEditor,
    TinkerEditorConfig,
    demonstration_response,
)
from duet.phase_e.packet import EvidencePacket, assert_packet_boundary, build_packet
from duet.phase_e.prompt import build_messages
from duet.phase_e.reward import (
    BaselineCache,
    PatchScore,
    RolloutSettings,
    group_advantages,
    score_patch,
)
from duet.phase_e.score import (
    add_scoring_arguments,
    allowed_actions_from,
    cost_block,
    delta_statistics,
    load_harness,
    noise_floor,
)
from duet.rollout.policy import add_policy_arguments, build_policy_sampler, policy_config_from_args
from duet.rollout.trajectory import Trajectory


def sign_test(positives: int, total: int) -> float:
    """One-sided p-value for "gains outnumber losses" under a fair coin.

    Robust where the mean is not: it ignores how large each $\\Delta$ is, so a
    single batch whose baseline happened to run hot cannot swamp it.
    """
    if total <= 0:
        return 1.0
    tail = sum(math.comb(total, k) for k in range(positives, total + 1))
    return tail / (2**total)


async def run_packet(
    batch: PairedBatch,
    spec,
    settings: RolloutSettings,
    editor: Any,
    cache: BaselineCache,
    *,
    k: int,
    alpha: float,
    allowed_actions: frozenset[str] | None,
    packet_kwargs: dict[str, Any],
    on_event: Any = None,
) -> dict[str, Any]:
    """One packet: baseline, evidence, $K$ proposals, $K$ scores, one group."""
    kept: dict[str, list[Trajectory]] = {}
    await cache.get(batch, spec, keep=lambda name, rows: kept.setdefault(name, rows))

    packet = build_packet(kept["evidence"], batch_index=batch.index, **packet_kwargs)
    # Cheap relative to a rerun, and the one failure that would invalidate the
    # whole probe rather than merely degrade it.
    assert_packet_boundary(packet.to_dict())

    messages = build_messages(packet, spec, allowed_actions=allowed_actions)
    proposals: list[Proposal] = await editor.propose(messages, k=k)
    if on_event:
        on_event("proposed", batch, proposals)

    scores: list[PatchScore] = []
    for proposal in proposals:
        if proposal.patch is None:
            scores.append(
                PatchScore(
                    patch_id=f"b{batch.index}-k{proposal.index}",
                    ok=False,
                    reason=f"unparsed: {proposal.parse_error}",
                    alpha=alpha,
                )
            )
            continue
        score = await score_patch(
            proposal.patch,
            spec,
            batch,
            settings,
            baseline=cache,
            alpha=alpha,
            allowed_actions=allowed_actions,
        )
        scores.append(score)
        if on_event:
            on_event("scored", batch, score)

    return {
        "batch": batch,
        "packet": packet,
        "messages": messages,
        # What a demonstration is archived under, which is not always what
        # produced it: a narrowed action space is a way of sampling an action
        # the teacher avoids, not a configuration the trained editor is ever
        # run in. Same packet, same harness, full manual.
        "demonstration_messages": (
            messages if allowed_actions is None else build_messages(packet, spec)
        ),
        "proposals": proposals,
        "scores": scores,
        "advantages": group_advantages(scores),
    }


def summarise_probe(
    rounds: Sequence[dict[str, Any]], *, k: int, batch_size: int, sigma_w: float
) -> dict[str, Any]:
    proposals = [p for row in rounds for p in row["proposals"]]
    scores = [s for row in rounds for s in row["scores"]]
    stats = delta_statistics(scores)

    parsed = sum(1 for p in proposals if p.parsed)
    evaluated = [s for s in scores if s.ok and s.complete]
    evidence_positive = sum(1 for s in evaluated if (s.delta_evidence or 0) > 0)
    transfer_positive = sum(1 for s in evaluated if (s.delta_transfer or 0) > 0)

    hooks_targeted: Counter[str] = Counter()
    actions_used: Counter[str] = Counter()
    for proposal in proposals:
        if proposal.patch is None:
            continue
        for action in proposal.patch.actions:
            actions_used[str(action.get("type", "?"))] += 1
            if action.get("hook"):
                hooks_targeted[str(action["hook"])] += 1
            elif action.get("hook_id"):
                # replace_hook and delete_hook name an installed id rather than a
                # hook point, and dropping them would hide every edit to h0.
                hooks_targeted[f"existing:{action['hook_id']}"] += 1

    #: Best-of-K per packet: what the editor could reach if the group ranking
    #: worked perfectly, which is the ceiling GRPO climbs towards.
    best_of_k = [
        max((s.reward for s in row["scores"] if s.ok and s.complete), default=None)
        for row in rounds
    ]
    reachable = [value for value in best_of_k if value is not None]

    return {
        "packets": len(rounds),
        "k": k,
        "batch_size": batch_size,
        "proposals": len(proposals),
        "parsed": parsed,
        "parse_rate": round(parsed / len(proposals), 4) if proposals else 0.0,
        # Reported even at zero: a parse rate that falls because the budget ran
        # out reads exactly like one that falls because the prompt is unclear.
        "truncated": sum(1 for p in proposals if p.truncated),
        **stats,
        "sign_test": {
            "evidence_positive": evidence_positive,
            "transfer_positive": transfer_positive,
            "evaluated": len(evaluated),
            "p_evidence": round(sign_test(evidence_positive, len(evaluated)), 4),
            "p_transfer": round(sign_test(transfer_positive, len(evaluated)), 4),
        },
        "best_of_k": {
            "per_packet": [round(v, 4) if v is not None else None for v in best_of_k],
            "mean": round(sum(reachable) / len(reachable), 4) if reachable else 0.0,
            "positive_packets": sum(1 for v in reachable if v > 0),
        },
        "actions_used": dict(actions_used.most_common()),
        "hooks_targeted": dict(hooks_targeted.most_common()),
        "noise_floor": noise_floor(sigma_w, batch_size, len(evaluated), len(rounds)),
    }


def probe_verdict(summary: dict[str, Any], reference: dict[str, Any] | None) -> dict[str, Any]:
    """Go / no-go, and which of the three possible problems it is.

    The three fail differently and are worth telling apart. A protocol failure
    (the editor cannot emit the format) is a prompt fix. A legality failure (it
    emits patches the sandbox rejects) is a schema or examples fix. A signal
    failure (legal patches that do not move the number) is either too small a
    batch or too thin a packet, and the noise floor separates those two.
    """
    notes: list[str] = []
    parse_rate = summary["parse_rate"]
    legal_rate = summary.get("legal_rate", 0.0)
    evaluated = summary["sign_test"]["evaluated"]
    p_evidence = summary["sign_test"]["p_evidence"]
    p_transfer = summary["sign_test"]["p_transfer"]
    mean_reward = summary["reward"]["mean"]
    floor = summary.get("noise_floor") or {}
    mean_bar = float(floor.get("mean_2sigma") or 0.0)

    if parse_rate < 0.8:
        return {
            "verdict": "no-go",
            "diagnosis": "response protocol",
            "notes": [
                f"only {parse_rate:.0%} of completions yielded a patch object. Fix the "
                "prompt's answer format before reading anything else in this report; "
                "the reward numbers below are measuring formatting, not editing."
            ],
        }
    if legal_rate < 0.5:
        return {
            "verdict": "no-go",
            "diagnosis": "patch legality",
            "notes": [
                f"{legal_rate:.0%} of patches passed validation. Rejections are listed "
                "in `rejections`; if they cluster on one sandbox rule, state that rule "
                "more prominently or show an example. Do not touch the batch size yet.",
            ],
        }

    notes.append(f"{legal_rate:.0%} of patches were legal and {evaluated} were evaluated end to end")

    significant_mean = mean_reward > mean_bar > 0
    significant_sign = p_evidence <= 0.05
    if significant_mean:
        notes.append(
            f"mean r(P) = {mean_reward:+.4f} clears the {mean_bar:.4f} noise bar for a run "
            "of this shape"
        )
    else:
        notes.append(
            f"mean r(P) = {mean_reward:+.4f} sits inside the {mean_bar:.4f} noise bar, so the "
            "mean alone cannot carry a conclusion at this batch size"
        )
    notes.append(
        f"sign test: {summary['sign_test']['evidence_positive']}/{evaluated} patches improved "
        f"the evidence batch (p={p_evidence:.3f}), "
        f"{summary['sign_test']['transfer_positive']}/{evaluated} improved the unseen transfer "
        f"batch (p={p_transfer:.3f})"
    )

    if reference:
        gap = mean_reward - float(reference.get("reward_mean", 0.0))
        notes.append(
            f"hand-written controls averaged r(P) = {reference.get('reward_mean', 0.0):+.4f} on "
            f"the same harness; the teacher is {gap:+.4f} relative to them"
        )

    if significant_mean or significant_sign:
        verdict, diagnosis = "go", "editor produces measurable gains"
        notes.append(
            "build Phase-E on this reward function. Keep the sign test in the training "
            "report: it is the statistic that survives the batch sizes GRPO can afford."
        )
    elif summary["best_of_k"]["positive_packets"] >= 0.6 * summary["packets"]:
        verdict, diagnosis = "go", "best-of-K carries signal even if the mean does not"
        notes.append(
            f"{summary['best_of_k']['positive_packets']}/{summary['packets']} packets contained "
            f"at least one patch with r(P) > 0, mean best-of-K {summary['best_of_k']['mean']:+.4f}. "
            "GRPO ranks within a group rather than against zero, so a group that contains a "
            "good patch is a usable gradient even when the group's average is not."
        )
    else:
        verdict, diagnosis = "no-go", "legal patches, no measurable signal"
        notes.append(
            "patches are legal but do not move the batch. Separate the two causes before "
            f"spending more: if the per-patch noise floor ({floor.get('single_patch_2sigma', 0):.4f}) "
            "dwarfs the control patches' known effect, raise |B|; if the patches do not "
            "address the failures the packet reports, the packet is too thin."
        )

    return {
        "verdict": verdict,
        "diagnosis": diagnosis,
        "mean_reward": mean_reward,
        "noise_bar": mean_bar,
        "p_evidence": p_evidence,
        "notes": notes,
    }


def format_probe(summary: dict[str, Any], verdict: dict[str, Any]) -> str:
    lines = [
        f"probe: {summary['packets']} packets x {summary['k']} patches "
        f"on batches of {summary['batch_size']}",
        "",
        f"  parsed           {summary['parsed']}/{summary['proposals']} ({summary['parse_rate']:.0%})"
        + (f"  [{summary['truncated']} hit max_tokens]" if summary.get("truncated") else ""),
        f"  legal            {summary['legal']}/{summary['offered']} ({summary['legal_rate']:.0%})",
        f"  evaluated        {summary['evaluated']}",
        "",
        f"  {'':<18}{'mean':>9}{'median':>9}{'std':>9}{'min':>9}{'max':>9}{'>0':>8}",
    ]
    for name, key, rate in (
        ("delta evidence", "delta_evidence", "positive_evidence_rate"),
        ("delta transfer", "delta_transfer", "positive_transfer_rate"),
        ("reward r(P)", "reward", "positive_reward_rate"),
    ):
        block = summary[key]
        lines.append(
            f"  {name:<18}{block['mean']:>9.4f}{block['median']:>9.4f}{block['std']:>9.4f}"
            f"{block['min']:>9.4f}{block['max']:>9.4f}{summary[rate]:>7.0%}"
        )
    transitions = summary["transitions"]
    best = summary["best_of_k"]
    lines += [
        "",
        f"  transitions      fixed {transitions['fixed']}, regressed {transitions['regressed']}, "
        f"kept {transitions['kept']}, still failing {transitions['still_failing']}",
        f"  best of K        mean {best['mean']:+.4f}, positive in "
        f"{best['positive_packets']}/{summary['packets']} packets",
        f"  actions used     {summary['actions_used']}",
        f"  hooks targeted   {summary['hooks_targeted']}",
    ]
    if summary["rejections"]:
        lines += ["", "  rejections"]
        for reason, count in list(summary["rejections"].items())[:8]:
            lines.append(f"    {count:>3}  {reason[:110]}")
    lines += [
        "",
        f"verdict: {verdict['verdict'].upper()} — {verdict['diagnosis']}",
        *(f"  {note}" for note in verdict["notes"]),
    ]
    return "\n".join(lines)


def _sft_record(row: dict[str, Any], proposal: Proposal, score: PatchScore) -> dict[str, Any] | None:
    """One cold-start demonstration, in the shape section 3.3 asks for.

    None when the proposal cannot be imitated even though it scored: a patch is
    judged on what it does to the batch, a demonstration on whether it shows
    both halves of the answer.

    The prompt stored is the one the editor will face, not necessarily the one
    that drew this reply out of the teacher.
    """
    response = demonstration_response(proposal)
    if response is None:
        return None
    return {
        "batch_index": row["batch"].index,
        "reward": round(score.reward, 4),
        "delta_evidence": round(score.delta_evidence or 0.0, 4),
        "delta_transfer": round(score.delta_transfer or 0.0, 4),
        "messages": row["demonstration_messages"],
        "response": response,
    }


async def build_editor(args: Any):
    """The teacher endpoint, or a trained checkpoint, behind one protocol."""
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


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packets", type=int, default=8, help="paired batches, one packet each")
    parser.add_argument("--k", type=int, default=4, help="patches sampled per packet")
    add_scoring_arguments(parser)
    add_policy_arguments(parser)
    parser.add_argument(
        "--editor-backend",
        choices=["openai", "tinker"],
        default="openai",
        help="'openai' for the teacher endpoint, 'tinker' for a trained checkpoint",
    )
    parser.add_argument("--editor-model", default=None)
    parser.add_argument(
        "--editor-model-path",
        default=None,
        help="Tinker checkpoint for --editor-backend tinker; omitted means the untrained base model",
    )
    parser.add_argument(
        "--editor-renderer",
        default=None,
        help="must match the renderer the checkpoint was trained under; defaults to the editor's",
    )
    parser.add_argument("--editor-temperature", type=float, default=1.0)
    parser.add_argument("--editor-max-tokens", type=int, default=4096)
    parser.add_argument("--editor-concurrency", type=int, default=4)
    parser.add_argument("--max-traces", type=int, default=8)
    parser.add_argument("--max-packet-tokens", type=int, default=6000)
    parser.add_argument(
        "--reference",
        default=str(RUNS_ROOT / "score_reference" / "report.json"),
        help="a score run with the hand-written controls, to compare against; '' to skip",
    )
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    # --batches is meaningless here; one packet is one paired batch.
    args.batches = args.packets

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
    out_dir = Path(args.out) if args.out else RUNS_ROOT / f"probe-{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)
    lock = claim_output_dir(out_dir)  # noqa: F841 - the lock lives as long as this handle

    print(f"probe: {args.packets} packets x {args.k} patches on batches of {args.batch_size}")
    print(f"  editor {editor.config.describe()}")
    print(f"  harness {spec.name} ({spec.fingerprint()}), writing to {out_dir}\n")

    started = time.perf_counter()

    def on_event(kind: str, batch: PairedBatch, payload: Any) -> None:
        elapsed = time.perf_counter() - started
        if kind == "proposed":
            parsed = sum(1 for p in payload if p.parsed)
            print(f"  packet {batch.index}  editor returned {parsed}/{len(payload)} patches  [{elapsed:.0f}s]", flush=True)
        else:
            detail = (
                f"r={payload.reward:+.4f}  D_evid={payload.delta_evidence:+.4f}  "
                f"D_xfer={payload.delta_transfer:+.4f}"
                if payload.ok
                else f"illegal: {payload.reason[:70]}"
            )
            print(f"  packet {batch.index}  {payload.patch_id:<20} {detail}  [{elapsed:.0f}s]", flush=True)

    rounds: list[dict[str, Any]] = []
    kept = 0
    refused = 0
    with contextlib.ExitStack() as files:
        # Every artefact is appended as its packet finishes rather than written
        # once at the end. An h0 collection leg is twenty-five packets, about two
        # hours of paid rollouts, and a teacher timeout on the last one used to
        # discard all of them. `report.json` is still written only on a clean
        # finish, which is what tells a caller the leg ran to completion --
        # dropped here so that a rerun's stale one cannot be read as this
        # attempt's.
        (out_dir / "report.json").unlink(missing_ok=True)
        packets_out = files.enter_context((out_dir / "packets.jsonl").open("w"))
        proposals_out = files.enter_context((out_dir / "proposals.jsonl").open("w"))
        scores_out = files.enter_context((out_dir / "scores.jsonl").open("w"))
        demos_out = files.enter_context((out_dir / "sft_candidates.jsonl").open("w"))

        def persist(row: dict[str, Any]) -> None:
            nonlocal kept, refused
            index = row["batch"].index
            packet: EvidencePacket = row["packet"]
            packets_out.write(
                json.dumps(
                    {
                        "batch": row["batch"].to_dict(),
                        "packet": packet.to_dict(),
                        "markdown": packet.render_markdown(),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            for proposal in row["proposals"]:
                proposals_out.write(
                    json.dumps({"batch_index": index, **proposal.to_dict()}, ensure_ascii=False)
                    + "\n"
                )
            for score, advantage in zip(row["scores"], row["advantages"]):
                scores_out.write(
                    json.dumps(
                        {
                            "batch_index": index,
                            "advantage": round(advantage, 4),
                            **score.to_dict(),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            for proposal, score in zip(row["proposals"], row["scores"]):
                # Section 3.3 keeps the non-negative ones, not the positive ones,
                # and the difference is not pedantry at this batch size: sigma_w
                # is around 0.25, so a patch that genuinely helps still measures
                # slightly negative often enough that a strict threshold would
                # throw away demonstrations for being unlucky rather than wrong.
                if proposal.patch is not None and score.ok and score.complete and score.reward >= 0:
                    record = _sft_record(row, proposal, score)
                    if record is None:
                        refused += 1
                        continue
                    demos_out.write(json.dumps(record, ensure_ascii=False) + "\n")
                    kept += 1
            for handle in (packets_out, proposals_out, scores_out, demos_out):
                handle.flush()

        async with bench.open_client() as env:
            await env.health()
            settings.env = env
            cache = BaselineCache(settings)
            for batch in batches:
                row = await run_packet(
                    batch,
                    spec,
                    settings,
                    editor,
                    cache,
                    k=args.k,
                    alpha=args.alpha,
                    allowed_actions=allowed,
                    packet_kwargs={
                        "max_traces": args.max_traces,
                        "max_tokens": args.max_packet_tokens,
                    },
                    on_event=on_event,
                )
                rounds.append(row)
                persist(row)
    wall = time.perf_counter() - started

    sigma_w = 0.0
    calibration = Path(args.calibration) if args.calibration else None
    if calibration and calibration.exists():
        sigma_w = float(json.loads(calibration.read_text()).get("within_task", {}).get("sigma") or 0.0)

    reference = None
    reference_path = Path(args.reference) if args.reference else None
    if reference_path and reference_path.exists():
        payload = json.loads(reference_path.read_text())
        reference = {
            "source": str(reference_path),
            "reward_mean": payload["overall"]["reward"]["mean"],
            "delta_evidence_mean": payload["overall"]["delta_evidence"]["mean"],
            "per_patch": payload["per_patch"],
        }

    summary = summarise_probe(rounds, k=args.k, batch_size=args.batch_size, sigma_w=sigma_w)
    verdict = probe_verdict(summary, reference)
    episodes = 2 * args.batch_size * (len(rounds) + summary["evaluated"])

    report = {
        "label": f"Phase-E probe with {editor.config.name}",
        "harness": {"name": spec.name, "fingerprint": spec.fingerprint()},
        "summary": summary,
        "verdict": verdict,
        "reference": reference,
        "cost": {
            **cost_block(sampler, wall, episodes),
            "editor_usage": editor.usage(),
        },
        "config": {
            "benchmark": bench.name,
            "packets": args.packets,
            "k": args.k,
            "split": args.split,
            "batch_size": args.batch_size,
            "batch_seed": args.batch_seed,
            "batch_offset": args.batch_offset,
            "alpha": args.alpha,
            "actions": args.actions,
            "editor": editor.config.to_dict(),
            "policy": config.to_dict(),
        },
    }

    (out_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))

    print("\n" + format_probe(summary, verdict))
    print(f"\n{kept} cold-start demonstrations kept (legal, complete, r(P) >= 0)")
    if refused:
        # Loud on purpose. A demonstration silently emptied of its reasoning is
        # indistinguishable from a good one downstream, which is how the first
        # cold start trained an editor that never thinks.
        print(f"{refused} scored patches refused as demonstrations: no reasoning to imitate")
    print(f"wrote {out_dir}")
    return 0 if verdict["verdict"] == "go" else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))

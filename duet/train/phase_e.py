"""Phase-E: turn paired-batch reward into editor weights with GRPO.

    python -m duet.train.phase_e --state tinker://.../weights/sft-... --packets 8 --k 4

Algorithm 1 steps 2-14. One round takes a block of tasks, draws paired batches
from it, and for each batch asks the editor for $K$ patches, scores every one by
rerunning both halves of the pair, normalises the $K$ rewards within their group
and takes a gradient step. The policy is frozen throughout: nothing here changes
$\\phi$, and the only weights that move are the editor's.

The unit of work is the *update bundle* of step 4, not the packet. Every packet
in a bundle is sampled from the same $\\theta_{\\mathrm{old}}$, and one optimiser
step consumes the whole bundle, so a bundle of one is REINFORCE on a single group
and a bundle of the whole round is a single large batch. It is exposed because
the trade is real: a larger bundle averages over more groups before moving, and
buys that with more rollouts spent on weights that are already stale.

What makes this affordable at all is the shared baseline. The unpatched rerun of
a pair is computed once and reused by all $K$ patches drawn from it, which both
halves the variance of the comparison GRPO actually ranks on and saves $K-1$
reruns; see `calibrate.py`. Even so a round is not cheap -- a bundle of 4 packets
at $K=4$ is around 580 episodes -- and the rollouts, not the gradient steps,
are the entire cost.

Illegal, inert and incomplete patches score exactly zero, per step 9. That is a
deliberate part of the reward and not a fallback: it is what teaches the editor
to emit something the validator accepts. It also has a failure mode worth
watching, which is why `legal` is printed for every bundle. Zero is *better*
than a legal patch that made things worse, so in a group whose legal patches all
came out negative the gradient points towards illegality. A cold start whose
mean $r(P)$ is below zero is exactly the regime where that happens.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import random
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from duet.config import EDITOR_MODEL, RUNS_ROOT, claim_output_dir, load_dotenv
from duet.envs.registry import get_benchmark
from duet.harness.patch import apply_patch, validate_patch
from duet.harness.spec import HarnessSpec
from duet.phase_e.batches import make_paired_batches
from duet.phase_e.editor import Proposal, TinkerEditor, TinkerEditorConfig
from duet.phase_e.packet import EvidencePacket, aggregate_packets, assert_packet_boundary, build_packet
from duet.phase_e.probe import run_packet
from duet.phase_e.prompt import build_messages
from duet.phase_e.reward import BaselineCache, RolloutSettings, summarise_batch
from duet.phase_e.score import (
    add_scoring_arguments,
    allowed_actions_from,
    cost_block,
    load_harness,
)
from duet.rollout.driver import run_batch
from duet.rollout.policy import add_policy_arguments, build_tinker_sampler, policy_config_from_args
from duet.train.grpo import bundles_of, datum_from_sample


@dataclass
class PhaseEConfig:
    """One round of editor training: what to sample, score and step on."""

    #: Training weights to resume from, as saved by `save_state`. A sampler
    #: checkpoint is *not* accepted here and the server says so plainly; cold
    #: start writes both, and this wants the one under `/weights/`.
    state_path: str = ""
    base_model: str = EDITOR_MODEL.base_model
    #: Must match what the checkpoint was trained under, for the reason
    #: `TinkerEditorConfig` gives: a mismatch silently changes the token layout.
    renderer_name: str = EDITOR_MODEL.renderer_name
    lora_rank: int = 32
    learning_rate: float = 1e-5

    #: Patches per packet. This is the group GRPO normalises over, so it is also
    #: the number of rollout reruns each packet costs.
    k: int = 4
    temperature: float = 1.0
    max_tokens: int = 4096
    editor_concurrency: int = 4

    #: Paired batches drawn for the round, and how many share one optimiser step.
    packets: int = 8
    bundle_size: int = 4
    num_substeps: int = 1
    loss_fn: str = "importance_sampling"
    #: Samples longer than this are dropped from the step rather than truncated.
    #: A truncated sequence would train the editor on a reply it never made.
    max_length: int = 32_768

    alpha: float = 0.5
    max_traces: int = 8
    max_packet_tokens: int = 6000
    #: $M_{\\mathrm{gen}}$: candidates the trained editor may offer for the
    #: round's persistent patch before the round settles for $h_{t+1}=h_t$.
    gen_budget: int = 8
    #: Episodes the smoke test runs before a candidate is allowed to become the
    #: harness the next round inherits.
    smoke_tasks: int = 8
    #: Orders the bundles only. Distinct from the policy's sampling seed, which
    #: stays unset so that rerun variance is measured rather than suppressed.
    shuffle_seed: int = 0
    #: Paper frozen-editor / SFT-only editor: collect packets and
    #: write the persistent patch from these weights, but do not GRPO them.
    freeze_editor: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def datum_for(proposal: Proposal, advantage: float, *, max_length: int) -> Any | None:
    """One editor sample as a training datum, or None if it cannot be trained on.

    A proposal that is not `trainable` is refused here rather than inside
    `datum_from_sample`, because the reason is specific to this phase: a teacher
    behind a chat endpoint returns text and no tokens, and it is a different
    model, so retokenising its reply would credit tokens no editor ever drew.
    """
    if not proposal.trainable:
        return None
    return datum_from_sample(
        proposal.prompt,
        proposal.tokens,
        proposal.logprobs,
        advantage,
        max_length=max_length,
    )


def bundle_data(rows: Sequence[dict[str, Any]], *, max_length: int) -> tuple[list[Any], dict[str, int]]:
    """Every trainable sample in a bundle, with the reasons the rest were not.

    Groups whose $K$ rewards are all equal are skipped. Their advantages are
    zero by construction, so they would contribute an exactly zero gradient at
    the price of a forward pass over the longest prompts in the run.
    """
    data: list[Any] = []
    counts = {"samples": 0, "trained": 0, "flat_groups": 0, "untrainable": 0, "too_long": 0}
    for row in rows:
        advantages = row["advantages"]
        counts["samples"] += len(row["proposals"])
        if not advantages or all(abs(a) < 1e-12 for a in advantages):
            counts["flat_groups"] += 1
            continue
        for proposal, advantage in zip(row["proposals"], advantages):
            if not proposal.trainable:
                counts["untrainable"] += 1
                continue
            datum = datum_for(proposal, advantage, max_length=max_length)
            if datum is None:
                counts["too_long"] += 1
                continue
            data.append(datum)
            counts["trained"] += 1
    return data, counts


def bundle_metrics(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """What a bundle did, in the terms the run is judged by.

    `legal` leads because it is the quantity most likely to move in the wrong
    direction: zero reward for an illegal patch beats a negative reward for a
    legal one, so an editor whose patches mostly hurt can improve its return by
    getting worse at the format.
    """
    proposals = [p for row in rows for p in row["proposals"]]
    scores = [s for row in rows for s in row["scores"]]
    evaluated = [s for s in scores if s.ok and s.complete]
    rewards = [s.reward for s in evaluated]
    advantages = [a for row in rows for a in row["advantages"]]
    return {
        "packets": len(rows),
        "proposals": len(proposals),
        "parsed": sum(1 for p in proposals if p.parsed),
        "legal": len(evaluated),
        "legal_rate": round(len(evaluated) / len(proposals), 4) if proposals else 0.0,
        "reward_mean": round(sum(rewards) / len(rewards), 4) if rewards else 0.0,
        "reward_positive": sum(1 for r in rewards if r > 0),
        "best_of_k": round(
            sum(max((s.reward for s in row["scores"] if s.ok and s.complete), default=0.0) for row in rows)
            / len(rows),
            4,
        )
        if rows
        else 0.0,
        "advantage_absmean": round(sum(abs(a) for a in advantages) / len(advantages), 4)
        if advantages
        else 0.0,
    }


@dataclass
class PersistentPatch:
    """Step 15's outcome: the harness the next round inherits, and how it got there."""

    harness: HarnessSpec
    patch: Any = None
    installed: bool = False
    attempts: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "installed": self.installed,
            "patch": self.patch.to_dict() if self.patch is not None else None,
            "harness_fingerprint": self.harness.fingerprint(),
            "attempts": list(self.attempts),
        }


async def collect_evidence_packet(
    batch: Any,
    spec: HarnessSpec,
    settings: RolloutSettings,
    *,
    packet_kwargs: dict[str, Any],
) -> EvidencePacket:
    """Unpatched evidence rollouts only -- no transfer half, no K scored patches.

    Frozen-editor still needs the packet that step 15 reads, and that packet is
    built from the evidence batch under the live $(\\phi,h)$. The transfer half
    and the $K$ patched reruns exist only to train $\\theta$, which this path
    does not do.
    """
    trajectories = await run_batch(
        list(batch.evidence),
        spec,
        settings.env,
        settings.sampler,
        concurrency=settings.concurrency,
        token_counter=settings.token_counter,
        max_context_tokens=settings.max_context_tokens,
    )
    packet = build_packet(trajectories, batch_index=batch.index, **packet_kwargs)
    assert_packet_boundary(packet.to_dict())
    return packet


async def choose_persistent_patch(
    packets: Sequence[EvidencePacket],
    spec: HarnessSpec,
    editor: Any,
    settings: RolloutSettings,
    *,
    smoke_tasks: Sequence[Any],
    budget: int,
    allowed_actions: frozenset[str] | None,
    max_traces: int,
) -> PersistentPatch:
    """Step 15: the first candidate to survive every gate becomes $h_{t+1}$.

    The round's packets are pooled into the one aggregate packet
    $\\bar s_t^{\\mathrm{train}}$ that `aggregate_packets` builds, so the patch
    that persists is written against the round's failures as a whole rather than
    against whichever batch happened to be sampled last.

    Three of the four gates are already inside `validate_patch`: the static
    check, the sandbox compile of every hook body, and the refusal of a patch
    that changes nothing. What it cannot know is whether a hook that compiles
    also survives contact with an episode, so a candidate that passes is
    installed on a copy and actually run. Only a crash disqualifies it -- the
    smoke test asks whether the harness works, not whether it helps, and the
    question of whether it helps was already answered by the reward that trained
    the editor which wrote it.

    Being a smoke test, it is not a guarantee: a hook can be fine on these
    episodes and fault on a page they never reach. It buys the cheap half of the
    assurance, which is that the next round does not begin on a harness that
    fails immediately.

    Returning $h_t$ unchanged is a normal outcome, not a failure. Step 15 says
    so explicitly, and a round that installs nothing has still trained $\\theta$.
    """
    if not packets or budget <= 0:
        return PersistentPatch(harness=spec)

    aggregate = aggregate_packets(packets, max_traces=max_traces)
    assert_packet_boundary(aggregate.to_dict())
    messages = build_messages(aggregate, spec, allowed_actions=allowed_actions)
    # The whole budget is drawn at once because generation is cheap beside the
    # smoke test, and walking the samples in order keeps "first" exact.
    proposals = await editor.propose(messages, k=budget)

    attempts: list[dict[str, Any]] = []
    for proposal in proposals:
        if proposal.patch is None:
            attempts.append({"index": proposal.index, "refused": f"unparsed: {proposal.parse_error[:80]}"})
            continue
        report = validate_patch(proposal.patch, spec, allowed_actions=allowed_actions)
        if not report.ok:
            attempts.append({"index": proposal.index, "refused": report.reason[:80]})
            continue

        candidate, _report = apply_patch(proposal.patch, spec, allowed_actions=allowed_actions)
        trajectories = await run_batch(
            list(smoke_tasks),
            candidate,
            settings.env,
            settings.sampler,
            concurrency=settings.concurrency,
            token_counter=settings.token_counter,
            max_context_tokens=settings.max_context_tokens,
        )
        outcome = summarise_batch(trajectories)
        if outcome.errors:
            attempts.append(
                {
                    "index": proposal.index,
                    "refused": f"smoke test: {outcome.errors}/{len(smoke_tasks)} episodes errored",
                }
            )
            continue

        attempts.append({"index": proposal.index, "installed": True, "smoke_j": round(outcome.j, 4)})
        return PersistentPatch(
            harness=candidate, patch=proposal.patch, installed=True, attempts=attempts
        )

    return PersistentPatch(harness=spec, attempts=attempts)


async def run_phase_e(config: PhaseEConfig, args: argparse.Namespace, out_dir: Path) -> dict[str, Any]:
    """Steps 2-14 for one round, returning the report and the new checkpoint."""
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

    spec = load_harness(args.harness, args.benchmark)
    allowed = allowed_actions_from(args)
    bench = get_benchmark(args.benchmark)
    bench.check_split(args.split)
    batches = make_paired_batches(
        bench.load_split(args.split),
        batch_size=args.batch_size,
        count=config.packets,
        seed=args.batch_seed,
        offset=args.batch_offset,
    )
    # Step 3. Shuffled before partitioning so a bundle is not systematically the
    # easy or the hard end of the block, which at four packets a bundle would
    # otherwise be visible as a trend across the round.
    order = list(batches)
    random.Random(config.shuffle_seed).shuffle(order)
    bundles = bundles_of(order, config.bundle_size)

    service = tinker.ServiceClient()
    tokenizer = tokenizer_utils.get_tokenizer(config.base_model)
    renderer = renderers.get_renderer(config.renderer_name, tokenizer, model_name=config.base_model)
    training = await service.create_lora_training_client_async(
        base_model=config.base_model, rank=config.lora_rank
    )
    if config.state_path:
        await (await training.load_state_async(config.state_path)).result_async()

    policy_config = policy_config_from_args(args)
    sampler, token_counter = await build_tinker_sampler(policy_config, max_concurrency=args.concurrency)
    settings = RolloutSettings(
        env=None,
        sampler=sampler,
        concurrency=args.concurrency,
        token_counter=token_counter,
        max_context_tokens=policy_config.max_context_tokens,
    )

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    started = time.perf_counter()
    if config.freeze_editor:
        print(f"phase-e (frozen): {config.packets} packets, no GRPO, patch from theta_0")
    else:
        print(f"phase-e: {config.packets} packets x k={config.k} in {len(bundles)} bundles")
    print(f"  editor {config.base_model} from {config.state_path or 'base weights, untrained'}")
    print(f"  harness {spec.name} ({spec.fingerprint()}), writing to {out_dir}\n")

    steps: list[dict[str, Any]] = []
    editor_usage = {"requests": 0, "failures": 0, "prompt_tokens": 0, "completion_tokens": 0}
    collected: list[EvidencePacket] = []
    persistent: PersistentPatch | None = None

    def write_report(model_path: str | None, state_path: str | None) -> dict[str, Any]:
        """Written after every bundle, for the reason cold start learned it.

        A round is hours of paid rollouts. A checkpoint whose address only
        appears in the final report is lost to any interruption before it.
        """
        report = {
            "model_path": model_path,
            "state_path": state_path,
            "config": config.to_dict(),
            "scoring": {
                "benchmark": bench.name,
                "split": args.split,
                "batch_size": args.batch_size,
                "batch_seed": args.batch_seed,
                "batch_offset": args.batch_offset,
                "harness": args.harness,
                "actions": args.actions,
            },
            "policy": policy_config.to_dict(),
            "steps": steps,
            "persistent_patch": persistent.to_dict() if persistent is not None else None,
            "editor_usage": dict(editor_usage),
            "wall_seconds": round(time.perf_counter() - started, 1),
        }
        (out_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
        return report

    model_path: str | None = None
    state_path: str | None = None

    with contextlib.ExitStack() as files:
        scores_out = files.enter_context((out_dir / "scores.jsonl").open("w"))

        async with bench.open_client() as env:
            await env.health()
            settings.env = env
            cache = BaselineCache(settings)
            packet_kwargs = {
                "max_traces": config.max_traces,
                "max_tokens": config.max_packet_tokens,
            }

            if config.freeze_editor:
                for batch in order:
                    packet = await collect_evidence_packet(
                        batch, spec, settings, packet_kwargs=packet_kwargs
                    )
                    collected.append(packet)
                    scores_out.write(
                        json.dumps({"bundle": 0, "batch_index": batch.index, "frozen": True})
                        + "\n"
                    )
                    scores_out.flush()
                elapsed = time.perf_counter() - started
                steps.append(
                    {
                        "bundle": 0,
                        "packets": len(collected),
                        "proposals": 0,
                        "parsed": 0,
                        "legal": 0,
                        "legal_rate": 0.0,
                        "reward_mean": 0.0,
                        "reward_positive": 0,
                        "best_of_k": 0.0,
                        "advantage_absmean": 0.0,
                        "samples": 0,
                        "trained": 0,
                        "flat_groups": 0,
                        "untrainable": 0,
                        "too_long": 0,
                        "seconds": round(elapsed, 1),
                        "frozen": True,
                    }
                )
                print(
                    f"  collected {len(collected)} packets, editor held at theta_0  [{elapsed:.0f}s]",
                    flush=True,
                )
                saved = await (
                    await training.save_weights_for_sampler_async(name=f"phase-e-frozen-{stamp}")
                ).result_async()
                model_path, state_path = str(saved.path), config.state_path
                write_report(model_path, state_path)

            for index, bundle in enumerate([] if config.freeze_editor else bundles):
                # Step 4. Every packet in this bundle is sampled from these
                # weights, and they stop being the live ones the moment the
                # optimiser runs at the end of it. The checkpoint behind this
                # client is ephemeral; the durable pair is saved after the step.
                sampling_client = await training.save_weights_and_get_sampling_client_async()
                editor = TinkerEditor(
                    sampling_client,
                    renderer,
                    TinkerEditorConfig(
                        base_model=config.base_model,
                        renderer_name=config.renderer_name,
                        temperature=config.temperature,
                        max_tokens=config.max_tokens,
                        max_concurrency=config.editor_concurrency,
                    ),
                )

                rows: list[dict[str, Any]] = []
                for batch in bundle:
                    row = await run_packet(
                        batch,
                        spec,
                        settings,
                        editor,
                        cache,
                        k=config.k,
                        alpha=config.alpha,
                        allowed_actions=allowed,
                        packet_kwargs={
                            "max_traces": config.max_traces,
                            "max_tokens": config.max_packet_tokens,
                        },
                        on_event=None,
                    )
                    rows.append(row)
                    collected.append(row["packet"])
                    for score, advantage in zip(row["scores"], row["advantages"]):
                        scores_out.write(
                            json.dumps(
                                {
                                    "bundle": index,
                                    "batch_index": row["batch"].index,
                                    "advantage": round(advantage, 4),
                                    **score.to_dict(),
                                },
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
                    scores_out.flush()

                metrics = bundle_metrics(rows)
                data, counts = bundle_data(rows, max_length=config.max_length)
                # Step 13. Nothing to step on is not an error: a bundle whose
                # groups were all flat says the editor drew $K$ indistinguishable
                # patches, which is information about the editor, not a fault.
                if data:
                    await train_step(
                        data,
                        training,
                        learning_rate=config.learning_rate,
                        num_substeps=min(config.num_substeps, len(data)),
                        loss_fn=config.loss_fn,
                    )

                usage = editor.usage()
                for key in editor_usage:
                    editor_usage[key] += int(usage.get(key, 0))

                elapsed = time.perf_counter() - started
                steps.append({"bundle": index, **metrics, **counts, "seconds": round(elapsed, 1)})
                print(
                    f"  bundle {index}  legal {metrics['legal']}/{metrics['proposals']} "
                    f"({metrics['legal_rate']:.0%})  r={metrics['reward_mean']:+.4f}  "
                    f"best-of-k={metrics['best_of_k']:+.4f}  |A|={metrics['advantage_absmean']:.3f}  "
                    f"trained {counts['trained']}"
                    + (f"  flat {counts['flat_groups']}" if counts["flat_groups"] else "")
                    + f"  [{elapsed:.0f}s]",
                    flush=True,
                )

                saved = await (
                    await training.save_weights_for_sampler_async(name=f"phase-e-{stamp}-m{index}")
                ).result_async()
                state = await (
                    await training.save_state_async(name=f"phase-e-{stamp}-m{index}")
                ).result_async()
                model_path, state_path = str(saved.path), str(state.path)
                write_report(model_path, state_path)

            # Step 15, from $\theta_{t+1}$ rather than from any bundle's
            # $\theta_{\mathrm{old}}$: the harness the next round inherits is
            # written by the editor as the round left it.
            smoke = [task for batch in order for task in batch.evidence][: config.smoke_tasks]
            final_editor = TinkerEditor(
                await training.save_weights_and_get_sampling_client_async(),
                renderer,
                TinkerEditorConfig(
                    base_model=config.base_model,
                    renderer_name=config.renderer_name,
                    temperature=config.temperature,
                    max_tokens=config.max_tokens,
                    max_concurrency=config.editor_concurrency,
                ),
            )
            persistent = await choose_persistent_patch(
                collected,
                spec,
                final_editor,
                settings,
                smoke_tasks=smoke,
                budget=config.gen_budget,
                allowed_actions=allowed,
                max_traces=config.max_traces,
            )
            usage = final_editor.usage()
            for key in editor_usage:
                editor_usage[key] += int(usage.get(key, 0))

            (out_dir / "harness.json").write_text(persistent.harness.to_json())
            if persistent.installed:
                print(
                    f"\n  persistent patch installed after {len(persistent.attempts)} "
                    f"candidate(s): {spec.fingerprint()} -> {persistent.harness.fingerprint()}"
                )
            else:
                print(
                    f"\n  no persistent patch: {len(persistent.attempts)} candidate(s) refused, "
                    f"harness stays at {spec.fingerprint()}"
                )

    report = write_report(model_path, state_path)
    # Same accounting as the probe, so a round's cost can be read against one:
    # each pair is rerun once unpatched and once per patch that got far enough
    # to be evaluated, over both halves of the pair.
    evaluated = sum(int(step["legal"]) for step in steps)
    if config.freeze_editor:
        episodes = args.batch_size * config.packets
    else:
        episodes = 2 * args.batch_size * (config.packets + evaluated)
    report["cost"] = {
        **cost_block(sampler, report["wall_seconds"], episodes),
        "editor_usage": dict(editor_usage),
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    return report


def build_parser() -> argparse.ArgumentParser:
    """The round's flags, exposed so the loop can call this phase as the CLI does.

    `duet.train.loop` drives a round by building an argv list and parsing it here
    rather than by assembling a `Namespace` field by field. That way the argv it
    logs for each stage is exactly a command a person can rerun, and a flag added
    below cannot go missing from the loop's invocation without argparse saying so.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", default="", help="training weights to resume from")
    parser.add_argument("--packets", type=int, default=8, help="paired batches for the round")
    # §4.1 pre-registers $K=8$, which is what makes the round's Phase-E budget the
    # ~2,300 episodes §4.1 accounts for: $256$ shared baseline plus
    # $8\times8\times2\times16$ patched reruns. A smaller default would quietly
    # halve the editor's candidates for any run launched without an override.
    parser.add_argument("--k", type=int, default=8, help="patches sampled per packet")
    parser.add_argument("--bundle-size", type=int, default=4, help="packets per optimiser step")
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--lora-rank", type=int, default=32)
    parser.add_argument("--num-substeps", type=int, default=1)
    parser.add_argument("--loss-fn", default="importance_sampling")
    parser.add_argument("--max-length", type=int, default=32_768)
    parser.add_argument("--editor-base-model", default=EDITOR_MODEL.base_model)
    parser.add_argument("--editor-renderer", default=EDITOR_MODEL.renderer_name)
    parser.add_argument("--editor-temperature", type=float, default=1.0)
    parser.add_argument("--editor-max-tokens", type=int, default=4096)
    parser.add_argument("--editor-concurrency", type=int, default=4)
    parser.add_argument("--max-traces", type=int, default=8)
    parser.add_argument("--max-packet-tokens", type=int, default=6000)
    parser.add_argument(
        "--gen-budget", type=int, default=8, help="candidates allowed for the persistent patch"
    )
    parser.add_argument(
        "--smoke-tasks", type=int, default=8, help="episodes a candidate must survive to be installed"
    )
    parser.add_argument("--shuffle-seed", type=int, default=0, help="orders the update bundles")
    parser.add_argument(
        "--freeze-editor",
        action="store_true",
        help="hold theta at --state: collect packets and write the persistent patch, but do not GRPO",
    )
    add_scoring_arguments(parser)
    add_policy_arguments(parser)
    # `add_scoring_arguments` defaults to the SFT partition because it was written
    # for cold-start collection. Online training must draw from $\mathcal T$
    # instead: §4.1 keeps the SFT partition out of Phase-E and Phase-P, and
    # inheriting that default would silently train a round on demonstration tasks.
    parser.set_defaults(split="train_rl")
    parser.add_argument("--out", default=None)
    return parser


def config_from_args(args: argparse.Namespace) -> PhaseEConfig:
    """Read the parsed flags into a config, and settle `--batches` against them.

    `add_scoring_arguments` calls the count `--batches`; this phase calls it
    `--packets`. They are the same number and the second is authoritative, so it
    is copied over rather than left to disagree.
    """
    args.batches = args.packets
    return PhaseEConfig(
        state_path=args.state,
        base_model=args.editor_base_model,
        renderer_name=args.editor_renderer,
        lora_rank=args.lora_rank,
        learning_rate=args.learning_rate,
        k=args.k,
        temperature=args.editor_temperature,
        max_tokens=args.editor_max_tokens,
        editor_concurrency=args.editor_concurrency,
        packets=args.packets,
        bundle_size=args.bundle_size,
        num_substeps=args.num_substeps,
        loss_fn=args.loss_fn,
        max_length=args.max_length,
        alpha=args.alpha,
        max_traces=args.max_traces,
        max_packet_tokens=args.max_packet_tokens,
        gen_budget=args.gen_budget,
        smoke_tasks=args.smoke_tasks,
        shuffle_seed=args.shuffle_seed,
        freeze_editor=bool(args.freeze_editor),
    )


async def main() -> int:
    args = build_parser().parse_args()
    config = config_from_args(args)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    out_dir = Path(args.out) if args.out else RUNS_ROOT / f"phase-e-{stamp}"
    report = await run_phase_e(config, args, out_dir)

    print(f"\n  {len(report['steps'])} bundles in {report['wall_seconds']:.0f}s")
    for step in report["steps"]:
        print(
            f"  bundle {step['bundle']}  legal {step['legal_rate']:.0%}  "
            f"r={step['reward_mean']:+.4f}  trained {step['trained']}"
        )
    installed = (report.get("persistent_patch") or {}).get("installed")
    print(f"  persistent patch: {'installed' if installed else 'none, harness unchanged'}")
    print(f"\nmodel_path: {report['model_path']}")
    print(f"state_path: {report['state_path']}")
    print(f"wrote {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))

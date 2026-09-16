"""Algorithm 1's outer loop: alternate the two phases, and pick what gets tested.

    python -m duet.train.loop --editor-state tinker://.../weights/sft-... --out runs/duet_main
    python -m duet.train.loop --variant policy_only --out runs/webshop_policy_only
    python -m duet.train.loop --variant editor_only --editor-state tinker://.../weights/sft-... --out runs/webshop_editor_only
    python -m duet.train.loop --variant frozen_editor --editor-state tinker://.../weights/sft-... --out runs/webshop_frozen_editor
    python -m duet.train.loop --variant no_transfer --editor-state tinker://.../weights/sft-... --out runs/webshop_no_transfer
    python -m duet.train.loop --variant no_evidence --editor-state tinker://.../weights/sft-... --out runs/webshop_no_evidence

Steps 1 and 16-30. The two phases already do their own work; what is left is the
bookkeeping around them, and the bookkeeping is where a run of this shape goes
wrong quietly. The full method's round is four stages -- train the editor,
evaluate the harness it produced, train the policy, evaluate that -- and each
one writes a checkpoint or a number that the choice of $C_{n^*}$ depends on.
`--variant policy_only` drops the editor stages, holds $h\\equiv h_0$, and spends
the same Phase-P budget the full method spends per round.

Three details are easy to get subtly wrong and are therefore spelled out here.

$n^*_{\\mathrm{prev}}$ is captured once at the top of the round, per step 2, and
compared once at the end, per step 27. Staleness is a property of the round, not
of a checkpoint: a round counts as stagnant only when *neither* of its two new
checkpoints beat the best so far. Comparing per checkpoint would double the
patience.

$\\Omega_{t+1}$ absorbs $h_{t+1}$ at step 24, after Phase-P has already run. So
the pool Phase-P draws its off-policy harnesses from is $\\Omega_t$, which does
not contain this round's harness -- that one arrives through $\\rho$ instead, and
counting it twice would quietly raise the real $\\rho$.

Step 17 reuses a cached $J_{\\mathrm{val}}$ when $h_{t+1}=h_t$, which is a normal
outcome whenever the generation budget refused every candidate. The cache is
keyed on the pair actually measured, so it covers that case and also the case
where a later round edits its way back to a harness already seen.

Resuming is per stage. The state file is written only after a stage completes, so
picking up from it never double-counts a checkpoint; an interrupted stage is
redone from its start. Phase-E is the expensive one, and its own report preserves
the address of whatever partial checkpoint it had reached, so salvaging that is a
decision a person can make rather than one this loop makes silently.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import shlex
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

from duet.config import (
    POLICY_MODEL,
    RUNS_ROOT,
    TINKER_PRICE_CACHED_PROMPT_PER_MTOK,
    TINKER_PRICE_COMPLETION_PER_MTOK,
    TINKER_PRICE_PROMPT_PER_MTOK,
    claim_output_dir,
    load_dotenv,
)
from duet.envs.registry import DEFAULT_BENCHMARK, Task, add_benchmark_argument, get_benchmark
from duet.eval.report import TokenPrices, summarise
from duet.harness.spec import HarnessSpec
from duet.phase_e.batches import pool_capacity
from duet.phase_e.score import load_harness
from duet.rollout.driver import run_batch
from duet.rollout.policy import PolicyConfig, build_tinker_sampler

#: Stages of a round, in order. A round is resumable at any boundary.
#:
#: `policy_only` is the conventional policy-RL control of Figure 1(a) / paper
#: Appendix~\ref{app:ablation}: Phase-E is deleted and $h$ stays at $h_0$. It
#: matches the full method's Phase-P units, $K$, $\\mathcal B_t$, $T$, and
#: selection rule -- not the Phase-E episode count -- because the
#: pre-registered protocol uses the single-sided variants to isolate one
#: response, and gives the matched two-sided budget to Sequential E→P instead.
#: Doubling Phase-P here would make this control stronger than the full
#: method's own policy updates.
STAGES_BY_VARIANT = {
    "full": ("phase_e", "eval_e", "phase_p", "eval_p"),
    "policy_only": ("phase_p", "eval_p"),
    "editor_only": ("phase_e", "eval_e"),
    # Paper Appendix frozen editor / SFT-only editor: same
    # E→P stages as `full`, but Phase-E holds θ at θ₀. Packets are still
    # collected from the live (φ,h) and a persistent patch is still installed;
    # the editor is not GRPO'd.
    "frozen_editor": ("phase_e", "eval_e", "phase_p", "eval_p"),
    # Paper Appendix w/o transfer batch: same E→P as `full`, same θ₀, but
    # r(P)=Δ_{B_i} only (α=1). Transfer episodes still run so Δ_{B_i^+} is
    # logged; they just do not enter the editor reward.
    "no_transfer": ("phase_e", "eval_e", "phase_p", "eval_p"),
    # Paper Appendix w/o evidence batch: the mirror of `no_transfer`. Same
    # E→P and θ₀, but r(P)=Δ_{B_i^+} only (α=0). Evidence episodes still run
    # (they build the packet); they just do not enter the editor reward.
    "no_evidence": ("phase_e", "eval_e", "phase_p", "eval_p"),
}
STAGES = STAGES_BY_VARIANT["full"]
VARIANTS = tuple(STAGES_BY_VARIANT)


@dataclass
class LoopConfig:
    """Algorithm 1's inputs that the loop itself owns."""

    #: Which benchmark every split name, env client and episode below refers to.
    #: First field because it is what a reproduction has to fix before any other
    #: value here means anything.
    benchmark: str = DEFAULT_BENCHMARK

    #: Which sides of a round run. `full` is Algorithm 1; `policy_only` freezes
    #: $h\\equiv h_0$ and trains $\\phi$; `editor_only` freezes $\\phi\\equiv\\phi_0$
    #: and trains $\\theta$, accumulating harness patches; `frozen_editor` keeps
    #: the E→P alternation but draws every persistent patch from $\\theta_0$;
    #: `no_transfer` is `full` with $\\alpha=1$ (evidence-batch reward only);
    #: `no_evidence` is `full` with $\\alpha=0$ (transfer-batch reward only).
    variant: str = "full"

    #: $T$, $t_{\\min}$ and $L$. The pre-registered protocol fixes 10, 4 and 3.
    rounds: int = 10
    warmup: int = 4
    patience: int = 3

    #: $\\theta_0$: the editor's cold-start SFT training state. Required for
    #: every Phase-E variant. `policy_only` never trains $\\theta$ and leaves
    #: this empty.
    editor_state: str = ""
    #: $h_0$.
    harness: str = "h0"

    #: $\\mathcal B_t$. The same flags reach both phases, which is what makes them
    #: provably share a block rather than two samples of one split.
    #:
    #: The three sizes default to `None` and are filled from the benchmark's
    #: `RoundShape` below, because there is no size that is right for both: each
    #: benchmark's $|B|$ is fixed by its own measured $\\sigma_w$. A literal here
    #: would be WebShop's, and ALFWorld would inherit it without saying so.
    split: str = "train_rl"
    batch_size: int | None = None
    packets: int | None = None
    #: Packets per editor optimiser step. Forwarded to Phase-E, which owns the
    #: step itself; the loop carries it only so that the round's shape is one
    #: decision recorded in one place rather than a `--phase-e-extra` string.
    #: Not forwarded to Phase-P: that phase has a flag of the same name, but it
    #: divides `units` rather than packets and is unrelated to this number.
    bundle_size: int | None = None
    batch_seed: int = 20260603

    #: $\\mathcal T_{\\mathrm{val}}$. Sampling stays unseeded so these numbers are
    #: directly comparable with the Default baseline row.
    #:
    #: The first 200 of the official development split, not all 1,000: validation
    #: is the largest non-training cost of a round, and 200 brings a round from
    #: 4,816 episodes to 3,216. What it buys is paid for in selection precision.
    #: The paired noise on a $J_{\\mathrm{val}}$ comparison is
    #: $\\sqrt2\\sigma_w/\\sqrt n$, so it goes from 0.012 at $n=1000$ to 0.027
    #: here, against a per-checkpoint effect of a few thousandths. $J^*$ is a max
    #: over $2T$ such numbers and is therefore optimistically biased by roughly
    #: $1.87$ noise SDs, about 0.05 -- the size of the whole effect the run hopes
    #: to show. $n^*$ at this size is a coarse choice among late checkpoints
    #: rather than a reliable argmax, and §4.1 pre-registers it as such.
    #:
    #: The *first* 200 rather than a seeded sample of the 1,000, because the
    #: official order is already shuffled before the split is cut, so this slice
    #: is a random sample of the pool: contiguous blocks of 200 scatter like
    #: random draws (block-mean SD 0.0213 against 0.0247 for sampling), and index
    #: correlates with reward at $-0.023$. A sampling seed would therefore buy no
    #: statistical property and cost a subset identity to record and audit. It
    #: also leaves `val_offset` meaningful: 200/400/600/800 are four disjoint
    #: blocks that are just as random, which is how to re-check a selection.
    #:
    #: Empty means the benchmark's own validation split -- `dev` on WebShop,
    #: `valid` on ALFWorld. The arithmetic above is WebShop's, where 200 is a
    #: slice of 1,000. ALFWorld's `valid` is 200 games exactly, so the same
    #: `val_limit` takes all of it and `val_offset` has nowhere to move; the
    #: selection noise there is set by $\\sigma_w=0.4027$ on 200 binary
    #: outcomes, about 0.040 paired, against which $J^*$ over $2T$ checkpoints
    #: is optimistically biased by roughly 0.075. Checkpoint choice on ALFWorld
    #: is therefore coarser still, and §4.1's caveat applies to it doubly.
    val_split: str = ""
    val_limit: int = 200
    val_offset: int = 0
    val_concurrency: int = 16

    base_model: str = POLICY_MODEL.base_model
    renderer_name: str = POLICY_MODEL.renderer_name
    temperature: float = POLICY_MODEL.temperature
    max_tokens: int = POLICY_MODEL.max_tokens_per_turn
    max_context_tokens: int = POLICY_MODEL.max_context_tokens

    #: Forwarded verbatim to each phase, so the loop does not have to re-declare
    #: every knob the phases already expose.
    phase_e_extra: str = ""
    phase_p_extra: str = ""

    def __post_init__(self) -> None:
        """Fill the round's shape from the benchmark wherever it was left open.

        After this runs there are no `None`s left, so `to_dict` records the
        sizes the round actually used rather than the fact that they were
        defaulted -- a report has to be readable without knowing this file.
        """
        if self.variant not in STAGES_BY_VARIANT:
            raise ValueError(
                f"unknown variant {self.variant!r}; expected one of {', '.join(VARIANTS)}"
            )
        shape = get_benchmark(self.benchmark).round_shape
        if self.batch_size is None:
            self.batch_size = shape.batch_size
        if self.packets is None:
            self.packets = shape.packets
        if self.bundle_size is None:
            self.bundle_size = shape.bundle_size
        if not self.val_split:
            self.val_split = shape.val_split

    @property
    def stages(self) -> tuple[str, ...]:
        return STAGES_BY_VARIANT[self.variant]

    @property
    def first_stage(self) -> str:
        return self.stages[0]

    @property
    def trains_editor(self) -> bool:
        return "phase_e" in self.stages

    @property
    def freezes_editor(self) -> bool:
        return self.variant == "frozen_editor"

    @property
    def editor_alpha(self) -> float | None:
        """Override Phase-E's α. None means the phase default (0.5)."""
        if self.variant == "no_transfer":
            return 1.0
        if self.variant == "no_evidence":
            return 0.0
        return None

    @property
    def trains_policy(self) -> bool:
        return "phase_p" in self.stages

    def check_editor_state(self) -> None:
        """Refuse a Phase-E launch that would start the editor from base weights.

        Every variant that trains or freezes $\\theta$ needs the cold-start SFT
        checkpoint. Forgetting `--editor-state` would otherwise look like a
        completed run that never taught the editor a legal patch format.
        """
        if self.trains_editor and not self.editor_state:
            raise ValueError(
                "--editor-state is required: theta_0 is the cold-start SFT checkpoint"
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Checkpoint:
    """One $C_n=(\\phi,\\theta,h)$, and the validation number it was judged on.

    Both a `model_path` and a `state_path` are kept for each side because they
    are not interchangeable: sampling reads the former, resuming training reads
    the latter, and handing either one to the wrong place fails in a way that
    looks like a bad checkpoint rather than a bad address.
    """

    n: int
    round: int
    #: "E" or "P" -- which phase wrote it, i.e. step 16 or step 24.
    phase: str
    policy_model_path: str | None
    policy_state_path: str
    editor_model_path: str | None
    editor_state_path: str
    harness_path: str
    harness_fingerprint: str
    j_val: float | None = None
    #: Carried alongside $J_{\\mathrm{val}}$ and never used to select: §2 names both
    #: success and the shaped score as WebShop's headline metrics, and the two can
    #: move apart. A policy that buys sooner collects partial shaped credit for a
    #: roughly matching product while failing the exact match, so a rising `j_val`
    #: against a flat `success_rate` is the signature of that trade and is worth
    #: seeing per checkpoint rather than reconstructing from the eval reports.
    success_rate: float | None = None
    #: The pair had already been measured, per step 17.
    j_val_reused: bool = False
    eval_dir: str | None = None
    stage_dir: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> Checkpoint:
        known = {name for name in cls.__dataclass_fields__}
        return cls(**{key: value for key, value in payload.items() if key in known})


@dataclass
class LoopState:
    """Everything carried between rounds, and everything a resume needs.

    This is the file an interrupted run comes back to, so it holds addresses
    rather than objects: a Tinker path, a harness JSON on disk, a fingerprint.
    """

    #: $t$, and which of its stages runs next.
    round: int = 0
    stage: str = "phase_e"
    #: Copied from the config at start so a resume cannot silently switch
    #: variants and replay the wrong stages over an existing trajectory.
    variant: str = "full"
    n: int = 0
    j_best: float | None = None
    n_best: int = 0
    #: $n^*_{\\mathrm{prev}}$, captured at step 2 and read at step 27.
    n_best_at_round_start: int = 0
    n_stale: int = 0
    t_stop: int | None = None
    #: "early" per step 28, or "budget" per step 30.
    stop_reason: str | None = None

    checkpoints: list[Checkpoint] = field(default_factory=list)
    #: $\\Omega_t$, as `{path, fingerprint}`, deduplicated by fingerprint.
    pool: list[dict[str, str]] = field(default_factory=list)

    #: The live $\\phi$, $\\theta$ and $h$. Empty policy paths mean base weights,
    #: which is what $\\phi_0$ is: the policy is not cold-started.
    policy_model_path: str | None = None
    policy_state_path: str = ""
    editor_model_path: str | None = None
    editor_state_path: str = ""
    harness_path: str = "h0"

    #: $J_{\\mathrm{val}}$ by the pair it measured, for step 17.
    j_cache: dict[str, float] = field(default_factory=dict)
    #: The reported-only success rate, keyed the same way, so a reused
    #: $J_{\\mathrm{val}}$ brings its companion metric with it.
    success_cache: dict[str, float] = field(default_factory=dict)
    tally: dict[str, float] = field(
        default_factory=lambda: {"usd": 0.0, "episodes": 0, "wall_seconds": 0.0}
    )

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["checkpoints"] = [checkpoint.to_dict() for checkpoint in self.checkpoints]
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> LoopState:
        known = {name for name in cls.__dataclass_fields__} - {"checkpoints"}
        return cls(
            checkpoints=[Checkpoint.from_dict(item) for item in payload.get("checkpoints") or []],
            **{key: value for key, value in payload.items() if key in known},
        )

    def best(self) -> Checkpoint | None:
        for checkpoint in self.checkpoints:
            if checkpoint.n == self.n_best:
                return checkpoint
        return None


def cache_key(policy_model_path: str | None, harness_fingerprint: str) -> str:
    """Identifies the $(\\phi,h)$ pair a $J_{\\mathrm{val}}$ belongs to.

    The policy side is its sampler address, not its checkpoint index: two indices
    can name the same weights when a phase trained on nothing, and measuring that
    pair twice would spend a thousand episodes to learn a number already known.
    """
    return f"{policy_model_path or 'base'}::{harness_fingerprint}"


def block_slice(round_index: int, *, packets: int, capacity: int, batch_seed: int) -> tuple[int, int]:
    """Which paired batches are $\\mathcal B_t$, and under which shuffle of $\\mathcal T$.

    "Take the next block; if this pass over $\\mathcal T$ is used up, reshuffle and
    take again." A pass is cut at whole blocks rather than at the pool's capacity,
    so a block never straddles two shuffles -- which would make it neither the
    block of one pass nor of the next, and would silently reuse tasks.
    """
    if packets <= 0:
        raise ValueError("packets must be positive")
    blocks_per_pass = capacity // packets
    if blocks_per_pass == 0:
        raise ValueError(
            f"a block of {packets} paired batches does not fit in a pool of {capacity}"
        )
    return (round_index % blocks_per_pass) * packets, batch_seed + round_index // blocks_per_pass


def observe(state: LoopState, checkpoint: Checkpoint) -> bool:
    """Steps 18 and 26: keep the best point on the trajectory. True if it moved."""
    if checkpoint.j_val is None:
        return False
    if state.j_best is None or checkpoint.j_val > state.j_best:
        state.j_best = checkpoint.j_val
        state.n_best = checkpoint.n
        return True
    return False


def sidecar(checkpoint: Checkpoint) -> str:
    """The companion metric, for a log line that selection does not read."""
    if checkpoint.success_rate is None:
        return ""
    return f" success={checkpoint.success_rate:.3f}"


def settle_round(state: LoopState, config: LoopConfig) -> bool:
    """Steps 27-28: score the round for staleness, and say whether to stop.

    The comparison is against $n^*$ as it stood before Phase-E, so a round is
    stagnant only when neither of its checkpoints improved. The warm-up is
    unconditional: §3.2 keeps early rounds from deciding the trajectory's length,
    because their $J_{\\mathrm{val}}$ carries the difficulty of one task block as
    much as the state of either side.
    """
    if state.n_best == state.n_best_at_round_start:
        state.n_stale += 1
    else:
        state.n_stale = 0
    if state.round + 1 >= config.warmup and state.n_stale >= config.patience:
        state.t_stop = state.round + 1
        state.stop_reason = "early"
        return True
    return False


def conclude(state: LoopState, config: LoopConfig) -> tuple[int, str]:
    """Step 30: how the run ended, and why.

    Reaching $T$ is a fact about this invocation's budget rather than a decision
    the algorithm made, so it is derived here instead of being written into the
    state. Persisting it would make resuming with a larger $T$ read the previous
    budget as a stop and refuse to continue. An early stop is the opposite: §3.2
    makes it a decision about the trajectory, and it stays.
    """
    if state.stop_reason == "early":
        return int(state.t_stop or config.rounds), "early"
    return config.rounds, "budget"


def extend_pool(state: LoopState, harness_path: str, fingerprint: str) -> bool:
    """Step 24's $\\Omega_{t+1}\\leftarrow\\Omega_t\\cup\\{h_{t+1}\\}$, by value."""
    if any(entry["fingerprint"] == fingerprint for entry in state.pool):
        return False
    state.pool.append({"path": harness_path, "fingerprint": fingerprint})
    return True


def tally(state: LoopState, report: dict[str, Any]) -> None:
    """Accumulate what a stage spent, so the loop can report a run's total."""
    cost = report.get("cost") or {}
    state.tally["usd"] = round(state.tally["usd"] + float(cost.get("usd_total") or 0.0), 4)
    state.tally["episodes"] += int(cost.get("episodes") or report.get("episodes") or 0)
    state.tally["wall_seconds"] = round(
        state.tally["wall_seconds"] + float(report.get("wall_seconds") or 0.0), 1
    )


async def evaluate(
    config: LoopConfig,
    *,
    policy_model_path: str | None,
    spec: HarnessSpec,
    tasks: Sequence[Task],
    env: Any,
    out_dir: Path,
    label: str,
) -> dict[str, Any]:
    """$J_{\\mathrm{val}}(\\phi,h)$ on one frozen pair, through the same
    `summarise` the baselines were measured with.

    Reusing that function is the point: a $J_{\\mathrm{val}}$ computed by a second
    definition of "mean task reward" would not be comparable with the Default
    baseline, and that row is exactly what the trajectory has to be read against.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    policy = PolicyConfig(
        base_model=config.base_model,
        model_path=policy_model_path,
        renderer_name=config.renderer_name,
        temperature=config.temperature,
        max_tokens=config.max_tokens,
        max_context_tokens=config.max_context_tokens,
        seed=None,
    )
    sampler, token_counter = await build_tinker_sampler(
        policy, max_concurrency=config.val_concurrency
    )

    started = time.perf_counter()
    trajectories = await run_batch(
        list(tasks),
        spec,
        env,
        sampler,
        concurrency=config.val_concurrency,
        token_counter=token_counter,
        max_context_tokens=config.max_context_tokens,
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
        label=label,
    )
    report["policy"] = policy.to_dict()
    (out_dir / "harness.json").write_text(spec.to_json())
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    with (out_dir / "trajectories.jsonl").open("w") as handle:
        for trajectory in trajectories:
            handle.write(json.dumps(trajectory.to_dict(), ensure_ascii=False) + "\n")
    return report


async def measure(
    config: LoopConfig,
    state: LoopState,
    checkpoint: Checkpoint,
    *,
    tasks: Sequence[Task],
    env: Any,
    out_dir: Path,
) -> Checkpoint:
    """Evaluate a checkpoint, or reuse the number if this pair was already measured."""
    # Keyed on the harness as loaded rather than on the recorded fingerprint, so a
    # number can never be filed under a harness other than the one it measured.
    # The field is refreshed from the same load for the same reason.
    spec = load_harness(checkpoint.harness_path, config.benchmark)
    checkpoint.harness_fingerprint = spec.fingerprint()
    key = cache_key(checkpoint.policy_model_path, checkpoint.harness_fingerprint)
    if key in state.j_cache:
        checkpoint.j_val = state.j_cache[key]
        checkpoint.success_rate = state.success_cache.get(key)
        checkpoint.j_val_reused = True
        return checkpoint

    report = await evaluate(
        config,
        policy_model_path=checkpoint.policy_model_path,
        spec=spec,
        tasks=tasks,
        env=env,
        out_dir=out_dir,
        label=f"J_val(C_{checkpoint.n}) on {config.val_split}[{config.val_offset}:{config.val_offset + len(tasks)}]",
    )
    checkpoint.j_val = float(report["score"]["shaped_mean"])
    checkpoint.success_rate = float(report["score"]["success_rate"])
    checkpoint.eval_dir = str(out_dir)
    state.j_cache[key] = checkpoint.j_val
    state.success_cache[key] = checkpoint.success_rate
    tally(state, report)
    return checkpoint


def phase_e_argv(config: LoopConfig, state: LoopState, *, offset: int, seed: int, out_dir: Path) -> list[str]:
    """Round $t$'s Phase-E, as the command line that would run it by hand."""
    argv = [
        "--benchmark", config.benchmark,
        "--state", state.editor_state_path,
        "--harness", state.harness_path,
        "--split", config.split,
        "--batch-size", str(config.batch_size),
        "--packets", str(config.packets),
        "--bundle-size", str(config.bundle_size),
        "--batch-seed", str(seed),
        "--batch-offset", str(offset),
        "--base-model", config.base_model,
        "--renderer", config.renderer_name,
        "--temperature", str(config.temperature),
        "--max-tokens", str(config.max_tokens),
        "--max-context-tokens", str(config.max_context_tokens),
        "--out", str(out_dir),
    ]
    # Absent means base weights, and `--model-path ''` would not say that.
    if state.policy_model_path:
        argv += ["--model-path", state.policy_model_path]
    if config.freezes_editor:
        argv.append("--freeze-editor")
    argv += shlex.split(config.phase_e_extra)
    # After extras so a leftover `--alpha` in phase_e_extra cannot silently
    # undo the ablation. Last flag wins in argparse.
    if config.editor_alpha is not None:
        argv += ["--alpha", str(config.editor_alpha)]
    return argv


def phase_p_argv(
    config: LoopConfig, state: LoopState, *, harness_path: str, offset: int, seed: int, out_dir: Path
) -> list[str]:
    """Round $t$'s Phase-P. `--pool` is $\\Omega_t$, before step 24 extends it."""
    return [
        "--benchmark", config.benchmark,
        "--state", state.policy_state_path,
        "--harness", harness_path,
        "--pool", ",".join(entry["path"] for entry in state.pool),
        "--split", config.split,
        "--batch-size", str(config.batch_size),
        "--packets", str(config.packets),
        "--batch-seed", str(seed),
        "--batch-offset", str(offset),
        "--base-model", config.base_model,
        "--renderer", config.renderer_name,
        "--temperature", str(config.temperature),
        "--max-tokens", str(config.max_tokens),
        "--max-context-tokens", str(config.max_context_tokens),
        "--out", str(out_dir),
    ] + shlex.split(config.phase_p_extra)


async def run_loop(config: LoopConfig, out_dir: Path, *, resume: bool) -> dict[str, Any]:
    """Steps 1 and 16-30. Returns the final report, including $C_{n^*}$."""
    load_dotenv()
    import os

    if not os.environ.get("TINKER_API_KEY"):
        raise SystemExit("TINKER_API_KEY is not set. Export it, or add it to .env at the repo root.")
    try:
        config.check_editor_state()
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    from duet.train import phase_e as phase_e_module
    from duet.train import phase_p as phase_p_module

    out_dir.mkdir(parents=True, exist_ok=True)
    lock = claim_output_dir(out_dir)  # noqa: F841 - the lock lives as long as this handle
    state_file = out_dir / "state.json"

    bench = get_benchmark(config.benchmark)
    bench.check_split(config.split)
    bench.check_split(config.val_split)
    tasks = bench.load_split(config.val_split)[
        config.val_offset : config.val_offset + config.val_limit
    ]
    if not tasks:
        raise SystemExit(f"no tasks in {config.val_split}[{config.val_offset}:...]")
    capacity = pool_capacity(len(bench.load_split(config.split)), config.batch_size)

    def save() -> None:
        state_file.write_text(json.dumps(state.to_dict(), indent=2, ensure_ascii=False))

    fresh = not (resume and state_file.exists())
    if fresh:
        state = LoopState(
            stage=config.first_stage,
            variant=config.variant,
            editor_state_path=config.editor_state,
            harness_path=config.harness,
        )
    else:
        state = LoopState.from_dict(json.loads(state_file.read_text()))
        if state.variant != config.variant:
            raise SystemExit(
                f"{state_file} is variant={state.variant!r}, this invocation is "
                f"{config.variant!r}; pass a different --out or the matching --variant"
            )
        if state.stage not in config.stages and state.stop_reason != "early":
            raise SystemExit(
                f"{state_file} is at stage {state.stage!r}, which {config.variant} never runs"
            )
        # Anything but an early stop was a budget conclusion drawn by an earlier
        # invocation, so it must not survive into this one's round budget.
        if state.stop_reason != "early":
            state.stop_reason = None
            state.t_stop = None
        live = load_harness(state.harness_path, config.benchmark)
        print(
            f"resuming from round {state.round}, stage {state.stage}, n={state.n}, "
            f"h={live.fingerprint()}, J*={state.j_best} at n*={state.n_best}"
        )
        if state.stop_reason == "early":
            print(
                f"  this run already stopped early at t_stop={state.t_stop}; nothing will "
                f"run. Early stopping is a decision about the trajectory, not a budget, so "
                f"raising --rounds does not reopen it."
            )
        print()

    # $h_0$ comes from the config rather than from the state, which has already
    # moved on: printing the live harness under the label `h_0` would misreport
    # where a resumed run started.
    h0 = load_harness(config.harness, config.benchmark)
    print(f"duet loop: variant={config.variant}, T={config.rounds}, t_min={config.warmup}, L={config.patience}")
    print(f"  bench   {bench.name}")
    if config.freezes_editor:
        print(f"  theta_0 {config.editor_state} (frozen: every patch from theta_0)")
    elif config.trains_editor:
        print(f"  theta_0 {config.editor_state}")
    else:
        print("  theta_0 unused (policy-only: editor is not trained)")
    if config.trains_policy:
        print("  phi_0   base weights, untrained (policy is not cold-started)")
    else:
        print("  phi_0   base weights, frozen (editor-only: policy is not trained)")
    print(f"  h_0     {h0.name} ({h0.fingerprint()})" + (
        ", held for every round" if not config.trains_editor else ""
    ))
    print(f"  J_val   {config.val_split}[{config.val_offset}:{config.val_offset + len(tasks)}]")
    if config.variant == "no_transfer":
        print("  alpha   1.0 (no transfer batch: r(P)=Δ_evidence only)")
    elif config.variant == "no_evidence":
        print("  alpha   0.0 (no evidence batch: r(P)=Δ_transfer only)")
    print(f"  writing to {out_dir}\n")

    async with bench.open_client() as env:
        await env.health()

        # Step 1. $C_0=(\phi_0,\theta_0,h_0)$ and the cached $J^*$ it sets.
        if fresh:
            extend_pool(state, state.harness_path, h0.fingerprint())
            c0 = Checkpoint(
                n=0,
                round=-1,
                phase="init",
                policy_model_path=None,
                policy_state_path="",
                editor_model_path=None,
                editor_state_path=config.editor_state,
                harness_path=state.harness_path,
                harness_fingerprint=h0.fingerprint(),
            )
            state.checkpoints.append(c0)
            await measure(config, state, c0, tasks=tasks, env=env, out_dir=out_dir / "c0_eval")
            observe(state, c0)
            print(
                f"  C_0  J_val={c0.j_val:.4f}{sidecar(c0)}  "
                f"(J*={state.j_best:.4f}, n*={state.n_best})\n"
            )
            save()

        while state.round < config.rounds and state.stop_reason is None:
            t = state.round
            round_dir = out_dir / f"round-{t:02d}"
            offset, seed = block_slice(
                t, packets=config.packets, capacity=capacity, batch_seed=config.batch_seed
            )
            if state.stage == config.first_stage:
                state.n_best_at_round_start = state.n_best
                print(f"round {t}  block offset {offset} under shuffle {seed}")

            # -- steps 2-16: train the editor, and let it edit the harness ----
            if state.stage == "phase_e":
                argv = phase_e_argv(config, state, offset=offset, seed=seed, out_dir=round_dir / "phase_e")
                print(f"  phase-e: {shlex.join(argv)}")
                args = phase_e_module.build_parser().parse_args(argv)
                report = await phase_e_module.run_phase_e(
                    phase_e_module.config_from_args(args), args, round_dir / "phase_e"
                )
                tally(state, report)

                if config.freezes_editor:
                    # θ stays at θ₀. A sampler snapshot of those same weights is
                    # fine to record; a new training state is not.
                    state.editor_model_path = report["model_path"] or state.editor_model_path
                else:
                    state.editor_model_path = report["model_path"]
                    state.editor_state_path = report["state_path"] or state.editor_state_path
                harness_path = str(round_dir / "phase_e" / "harness.json")
                spec = load_harness(harness_path, config.benchmark)
                installed = bool((report.get("persistent_patch") or {}).get("installed"))
                if not installed:
                    # $h_{t+1}=h_t$. Keep pointing at $h_t$'s own file so the pool
                    # holds one entry per distinct harness rather than one per round.
                    harness_path = state.harness_path
                    spec = load_harness(harness_path, config.benchmark)

                state.n += 1
                state.checkpoints.append(
                    Checkpoint(
                        n=state.n,
                        round=t,
                        phase="E",
                        policy_model_path=state.policy_model_path,
                        policy_state_path=state.policy_state_path,
                        editor_model_path=state.editor_model_path,
                        editor_state_path=state.editor_state_path,
                        harness_path=harness_path,
                        harness_fingerprint=spec.fingerprint(),
                        stage_dir=str(round_dir / "phase_e"),
                    )
                )
                state.harness_path = harness_path
                print(
                    f"  h_{t + 1} {'installed' if installed else 'unchanged'}: {spec.fingerprint()}"
                )
                # Full method defers Omega until after Phase-P so this round's
                # harness arrives through rho, not the pool. Editor-only has no
                # Phase-P, so the new harness has to enter the pool here.
                if not config.trains_policy and extend_pool(state, harness_path, spec.fingerprint()):
                    print(f"  Omega grows to {len(state.pool)} harnesses")
                state.stage = "eval_e"
                save()

            # -- steps 17-18 -------------------------------------------------
            if state.stage == "eval_e":
                checkpoint = state.checkpoints[-1]
                await measure(
                    config, state, checkpoint, tasks=tasks, env=env, out_dir=round_dir / "eval_e"
                )
                moved = observe(state, checkpoint)
                print(
                    f"  C_{checkpoint.n} (E) J_val={checkpoint.j_val:.4f}{sidecar(checkpoint)}"
                    + ("  [reused]" if checkpoint.j_val_reused else "")
                    + f"  J*={state.j_best:.4f} n*={state.n_best}"
                    + ("  <- new best" if moved else "")
                )
                if config.trains_policy:
                    state.stage = "phase_p"
                    save()
                else:
                    stop = settle_round(state, config)
                    print(
                        f"  round {t} done: n_stale={state.n_stale}"
                        + (f", stopping early at t_stop={state.t_stop}" if stop else "")
                        + f"  [${state.tally['usd']:.2f}, {state.tally['episodes']} episodes]\n"
                    )
                    state.round += 1
                    state.stage = config.first_stage
                    save()
                    if stop:
                        break

            # -- steps 19-24: train the policy -------------------------------
            if state.stage == "phase_p":
                argv = phase_p_argv(
                    config,
                    state,
                    harness_path=state.harness_path,
                    offset=offset,
                    seed=seed,
                    out_dir=round_dir / "phase_p",
                )
                print(f"  phase-p: {shlex.join(argv)}")
                args = phase_p_module.build_parser().parse_args(argv)
                report = await phase_p_module.run_phase_p(
                    phase_p_module.config_from_args(args), args, round_dir / "phase_p"
                )
                tally(state, report)

                state.policy_model_path = report["model_path"]
                state.policy_state_path = report["state_path"] or state.policy_state_path
                spec = load_harness(state.harness_path, config.benchmark)

                state.n += 1
                state.checkpoints.append(
                    Checkpoint(
                        n=state.n,
                        round=t,
                        phase="P",
                        policy_model_path=state.policy_model_path,
                        policy_state_path=state.policy_state_path,
                        editor_model_path=state.editor_model_path,
                        editor_state_path=state.editor_state_path,
                        harness_path=state.harness_path,
                        harness_fingerprint=spec.fingerprint(),
                        stage_dir=str(round_dir / "phase_p"),
                    )
                )
                # Step 24, and only now: Phase-P above drew from $\Omega_t$.
                if extend_pool(state, state.harness_path, spec.fingerprint()):
                    print(f"  Omega grows to {len(state.pool)} harnesses")
                state.stage = "eval_p"
                save()

            # -- steps 25-28 -------------------------------------------------
            if state.stage == "eval_p":
                checkpoint = state.checkpoints[-1]
                await measure(
                    config, state, checkpoint, tasks=tasks, env=env, out_dir=round_dir / "eval_p"
                )
                moved = observe(state, checkpoint)
                print(
                    f"  C_{checkpoint.n} (P) J_val={checkpoint.j_val:.4f}{sidecar(checkpoint)}"
                    + ("  [reused]" if checkpoint.j_val_reused else "")
                    + f"  J*={state.j_best:.4f} n*={state.n_best}"
                    + ("  <- new best" if moved else "")
                )
                stop = settle_round(state, config)
                print(
                    f"  round {t} done: n_stale={state.n_stale}"
                    + (f", stopping early at t_stop={state.t_stop}" if stop else "")
                    + f"  [${state.tally['usd']:.2f}, {state.tally['episodes']} episodes]\n"
                )
                state.round += 1
                state.stage = config.first_stage
                save()
                if stop:
                    break

    save()
    t_stop, stop_reason = conclude(state, config)

    best = state.best()
    report = {
        "config": config.to_dict(),
        "t_stop": t_stop,
        "stop_reason": stop_reason,
        "N": state.n,
        "n_best": state.n_best,
        "j_best": state.j_best,
        "best_checkpoint": best.to_dict() if best is not None else None,
        "pool": list(state.pool),
        "checkpoints": [checkpoint.to_dict() for checkpoint in state.checkpoints],
        "trajectory": [
            {
                "n": checkpoint.n,
                "round": checkpoint.round,
                "phase": checkpoint.phase,
                "j_val": checkpoint.j_val,
                "success_rate": checkpoint.success_rate,
                "harness_fingerprint": checkpoint.harness_fingerprint,
            }
            for checkpoint in state.checkpoints
        ],
        "cost": dict(state.tally),
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    add_benchmark_argument(parser)
    parser.add_argument(
        "--variant",
        default="full",
        choices=VARIANTS,
        help="full = Algorithm 1; policy_only = Phase-P under h_0; editor_only = Phase-E under frozen phi_0; frozen_editor = E→P with patches from theta_0; no_transfer = full with alpha=1; no_evidence = full with alpha=0",
    )
    parser.add_argument(
        "--editor-state", default="", help="theta_0: the editor's cold-start SFT training state"
    )
    parser.add_argument("--harness", default="h0", help="h_0")
    parser.add_argument("--rounds", type=int, default=10, help="T")
    parser.add_argument("--warmup", type=int, default=4, help="t_min, rounds before early stop arms")
    parser.add_argument("--patience", type=int, default=3, help="L, stagnant rounds tolerated")
    parser.add_argument("--split", default="train_rl")
    # These four default to the benchmark's own `RoundShape`, so the help text
    # names the source rather than a number that would only be right for one of
    # them. `LoopConfig.__post_init__` does the filling.
    parser.add_argument("--batch-size", type=int, default=None, help="|B| (default: benchmark's)")
    parser.add_argument(
        "--packets", type=int, default=None, help="paired batches per block (default: benchmark's)"
    )
    parser.add_argument(
        "--bundle-size", type=int, default=None, help="packets per Phase-E step (default: benchmark's)"
    )
    parser.add_argument("--batch-seed", type=int, default=20260603)
    parser.add_argument("--val-split", default="", help="default: the benchmark's validation split")
    parser.add_argument("--val-limit", type=int, default=200)
    parser.add_argument("--val-offset", type=int, default=0)
    parser.add_argument("--val-concurrency", type=int, default=16)
    parser.add_argument("--base-model", default=POLICY_MODEL.base_model)
    parser.add_argument("--renderer", default=POLICY_MODEL.renderer_name)
    parser.add_argument("--temperature", type=float, default=POLICY_MODEL.temperature)
    parser.add_argument("--max-tokens", type=int, default=POLICY_MODEL.max_tokens_per_turn)
    parser.add_argument("--max-context-tokens", type=int, default=POLICY_MODEL.max_context_tokens)
    parser.add_argument("--phase-e-extra", default="", help="extra flags forwarded to Phase-E")
    parser.add_argument("--phase-p-extra", default="", help="extra flags forwarded to Phase-P")
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="start over even if the run directory holds a state.json",
    )
    parser.add_argument("--out", default=None)
    return parser


async def main() -> int:
    args = build_parser().parse_args()
    config = LoopConfig(
        benchmark=args.benchmark,
        variant=args.variant,
        rounds=args.rounds,
        warmup=args.warmup,
        patience=args.patience,
        editor_state=args.editor_state,
        harness=args.harness,
        split=args.split,
        batch_size=args.batch_size,
        packets=args.packets,
        bundle_size=args.bundle_size,
        batch_seed=args.batch_seed,
        val_split=args.val_split,
        val_limit=args.val_limit,
        val_offset=args.val_offset,
        val_concurrency=args.val_concurrency,
        base_model=args.base_model,
        renderer_name=args.renderer,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        max_context_tokens=args.max_context_tokens,
        phase_e_extra=args.phase_e_extra,
        phase_p_extra=args.phase_p_extra,
    )
    out_dir = Path(args.out) if args.out else RUNS_ROOT / "duet_loop"
    report = await run_loop(config, out_dir, resume=not args.no_resume)

    print(f"stopped at t={report['t_stop']} ({report['stop_reason']}), N={report['N']}")
    print("\n  n  round phase  J_val  success  harness")
    for row in report["trajectory"]:
        marker = " *" if row["n"] == report["n_best"] else "  "
        value = f"{row['j_val']:.4f}" if row["j_val"] is not None else "   -  "
        success = f"{row['success_rate']:.3f}" if row.get("success_rate") is not None else "  -  "
        print(
            f"{marker}{row['n']:>3} {row['round']:>5} {row['phase']:>5}  {value}   {success}  "
            f"{row['harness_fingerprint']}"
        )
    print(f"\n  C_{report['n_best']} selected, J*={report['j_best']:.4f}")
    print(f"  ${report['cost']['usd']:.2f}, {report['cost']['episodes']} episodes")
    print(f"wrote {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))

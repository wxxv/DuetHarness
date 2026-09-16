"""The paired-batch reward $r(P)$: what a patch is worth.

    Delta_B(P) = J_B(phi_t, Apply(h_t, P)) - J_B(phi_t, h_t)
    r(P)       = alpha * Delta_{B_i}(P) + (1 - alpha) * Delta_{B_i^+}(P)

with $r(P)=0$ whenever the patch is illegal, changes nothing, or could not be
evaluated end to end. This is the function Phase-E's GRPO calls; the probe calls
it too, so what a teacher is measured by and what the editor is trained on are
the same code path.

Two things here are not cosmetic.

*The baseline is shared.* All $K$ patches sampled from one packet are scored
against a single unpatched rerun of the pair. Rerunning it per patch would cost
$K-1$ extra reruns and add an independent noise term to every comparison, which
matters because GRPO ranks the $K$ patches against each other: a shared baseline
cancels out of that ranking, an unshared one does not. Calibration puts the saving
at a factor of two in the variance of the mean (see `calibrate.py`).

*Infrastructure failure is not a zero.* An episode that ended in `error` did not
measure a bad patch, it failed to measure anything. Folding those into the mean
would let a flaky env quietly teach the editor that some perfectly good patch is
worthless, so an incomplete evaluation scores zero *and says so*, and the probe
reports the rate separately.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Sequence

from duet.harness.patch import Patch, PatchError, PatchReport, apply_patch, validate_patch
from duet.harness.spec import HarnessSpec
from duet.phase_e.batches import PairedBatch, check_identity
from duet.rollout.driver import run_batch
from duet.rollout.trajectory import END_ERROR, Trajectory

DEFAULT_ALPHA = 0.5


@dataclass(frozen=True)
class BatchOutcome:
    """What one batch scored under one harness."""

    goal_indices: tuple[int, ...]
    rewards: tuple[float, ...]
    successes: tuple[bool, ...]
    errors: int
    harness_fingerprint: str

    @property
    def j(self) -> float:
        """$J_B$: mean task reward over the batch."""
        return sum(self.rewards) / len(self.rewards) if self.rewards else 0.0

    @property
    def success_rate(self) -> float:
        return sum(self.successes) / len(self.successes) if self.successes else 0.0

    @property
    def complete(self) -> bool:
        return self.errors == 0 and bool(self.rewards)

    def to_dict(self) -> dict[str, Any]:
        return {
            "j": round(self.j, 4),
            "success_rate": round(self.success_rate, 4),
            "errors": self.errors,
            "rewards": [round(value, 4) for value in self.rewards],
        }


@dataclass(frozen=True)
class PairOutcome:
    """One harness, evaluated on both halves of a paired batch."""

    evidence: BatchOutcome
    transfer: BatchOutcome

    @property
    def complete(self) -> bool:
        return self.evidence.complete and self.transfer.complete

    @property
    def errors(self) -> int:
        return self.evidence.errors + self.transfer.errors

    def to_dict(self) -> dict[str, Any]:
        return {"evidence": self.evidence.to_dict(), "transfer": self.transfer.to_dict()}


def summarise_batch(trajectories: Sequence[Trajectory]) -> BatchOutcome:
    return BatchOutcome(
        goal_indices=tuple(t.goal_index for t in trajectories),
        rewards=tuple(t.reward for t in trajectories),
        successes=tuple(t.success for t in trajectories),
        errors=sum(1 for t in trajectories if t.end_reason == END_ERROR),
        harness_fingerprint=trajectories[0].harness_fingerprint if trajectories else "",
    )


@dataclass
class RolloutSettings:
    """Everything the rerun needs that is not the harness or the tasks."""

    env: Any
    sampler: Any
    #: In-flight episodes per half-batch. `run_pair` runs both halves at once, so
    #: the env service sees up to twice this many sessions.
    concurrency: int = 16
    token_counter: Callable[[list[dict[str, Any]]], int] | None = None
    max_context_tokens: int | None = None


async def run_pair(
    batch: PairedBatch,
    spec: HarnessSpec,
    settings: RolloutSettings,
    *,
    keep: Callable[[str, list[Trajectory]], None] | None = None,
) -> PairOutcome:
    """Run both halves of a paired batch under one harness, concurrently.

    The halves are independent by construction, and an episode spends most of its
    wall clock waiting on the policy rather than on the environment, so running
    them one after the other would leave half the available concurrency idle.

    `keep` is handed the raw trajectories per half, which is how the probe gets
    the baseline rollouts it builds the evidence packet from without running them
    a second time. It is called after both halves finish, in a fixed order, so a
    caller can rely on it regardless of which half completed first.
    """
    halves = (("evidence", batch.evidence), ("transfer", batch.transfer))
    results = await asyncio.gather(
        *(
            run_batch(
                tasks,
                spec,
                settings.env,
                settings.sampler,
                concurrency=settings.concurrency,
                token_counter=settings.token_counter,
                max_context_tokens=settings.max_context_tokens,
            )
            for _name, tasks in halves
        )
    )

    outcomes: dict[str, BatchOutcome] = {}
    for (name, tasks), trajectories in zip(halves, results):
        check_identity(
            tasks,
            [t.goal_index for t in trajectories],
            where=f"batch {batch.index} {name} under {spec.name}",
        )
        if keep is not None:
            keep(name, trajectories)
        outcomes[name] = summarise_batch(trajectories)
    return PairOutcome(evidence=outcomes["evidence"], transfer=outcomes["transfer"])


class BaselineCache:
    """One unpatched rerun per (paired batch, harness), shared across patches.

    The lock is per key rather than global so two packets can be scored
    concurrently without either waiting on the other's baseline.
    """

    def __init__(self, settings: RolloutSettings) -> None:
        self._settings = settings
        self._outcomes: dict[str, PairOutcome] = {}
        self._locks: dict[str, asyncio.Lock] = {}
        self.reruns = 0
        self.hits = 0

    def _key(self, batch: PairedBatch, spec: HarnessSpec) -> str:
        return f"{batch.identity}@{spec.fingerprint()}"

    def peek(self, batch: PairedBatch, spec: HarnessSpec) -> PairOutcome | None:
        return self._outcomes.get(self._key(batch, spec))

    async def get(
        self,
        batch: PairedBatch,
        spec: HarnessSpec,
        *,
        keep: Callable[[str, list[Trajectory]], None] | None = None,
    ) -> PairOutcome:
        key = self._key(batch, spec)
        lock = self._locks.setdefault(key, asyncio.Lock())
        async with lock:
            cached = self._outcomes.get(key)
            if cached is not None:
                self.hits += 1
                return cached
            outcome = await run_pair(batch, spec, self._settings, keep=keep)
            self._outcomes[key] = outcome
            self.reruns += 1
            return outcome


def task_transitions(baseline: BatchOutcome, patched: BatchOutcome) -> dict[str, int]:
    """The four buckets of section 4.5, per task.

    Success is the verifier's own bar (reward == 1.0), so these counts read the
    same way the main results table does. They carry the sampler's noise like
    everything else -- a task can flip without any patch at all -- so they are
    reported as a distribution over many patches, never read off one.
    """
    counts = {"fixed": 0, "kept": 0, "regressed": 0, "still_failing": 0}
    for before, after in zip(baseline.successes, patched.successes):
        if after and not before:
            counts["fixed"] += 1
        elif after and before:
            counts["kept"] += 1
        elif before and not after:
            counts["regressed"] += 1
        else:
            counts["still_failing"] += 1
    return counts


@dataclass
class PatchScore:
    """Everything a patch earned, and why."""

    patch_id: str
    ok: bool
    reason: str = ""
    action_types: tuple[str, ...] = ()
    reward: float = 0.0
    delta_evidence: float | None = None
    delta_transfer: float | None = None
    alpha: float = DEFAULT_ALPHA
    complete: bool = False
    errors: int = 0
    baseline: PairOutcome | None = None
    patched: PairOutcome | None = None
    transitions: dict[str, int] = field(default_factory=dict)
    harness_fingerprint: str = ""

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "patch_id": self.patch_id,
            "ok": self.ok,
            "reason": self.reason,
            "action_types": list(self.action_types),
            "reward": round(self.reward, 4),
            "alpha": self.alpha,
            "complete": self.complete,
            "errors": self.errors,
            "harness_fingerprint": self.harness_fingerprint,
        }
        if self.delta_evidence is not None:
            payload["delta_evidence"] = round(self.delta_evidence, 4)
        if self.delta_transfer is not None:
            payload["delta_transfer"] = round(self.delta_transfer, 4)
        if self.baseline is not None:
            payload["baseline"] = self.baseline.to_dict()
        if self.patched is not None:
            payload["patched"] = self.patched.to_dict()
        if self.transitions:
            payload["transitions"] = dict(self.transitions)
        return payload


async def score_patch(
    patch: Patch,
    base: HarnessSpec,
    batch: PairedBatch,
    settings: RolloutSettings,
    *,
    baseline: BaselineCache,
    alpha: float = DEFAULT_ALPHA,
    allowed_actions: Iterable[str] | None = None,
) -> PatchScore:
    """Validate, install, rerun both batches, and return $r(P)$.

    Order matters: legality is decided before a single episode runs, so an
    illegal patch costs nothing but a schema check.
    """
    report: PatchReport = validate_patch(patch, base, allowed_actions=allowed_actions)
    if not report.ok:
        return PatchScore(
            patch_id=patch.patch_id,
            ok=False,
            reason=report.reason,
            action_types=patch.action_types(),
            alpha=alpha,
        )

    try:
        patched_spec, _ = apply_patch(patch, base, allowed_actions=allowed_actions)
    except PatchError as exc:  # already validated, so this is a runtime surprise
        return PatchScore(
            patch_id=patch.patch_id,
            ok=False,
            reason=str(exc),
            action_types=patch.action_types(),
            alpha=alpha,
        )

    base_outcome = await baseline.get(batch, base)
    patched_outcome = await run_pair(batch, patched_spec, settings)

    delta_evidence = patched_outcome.evidence.j - base_outcome.evidence.j
    delta_transfer = patched_outcome.transfer.j - base_outcome.transfer.j
    complete = base_outcome.complete and patched_outcome.complete
    errors = base_outcome.errors + patched_outcome.errors

    return PatchScore(
        patch_id=patch.patch_id,
        ok=True,
        reason="",
        action_types=patch.action_types(),
        reward=(alpha * delta_evidence + (1.0 - alpha) * delta_transfer) if complete else 0.0,
        delta_evidence=delta_evidence,
        delta_transfer=delta_transfer,
        alpha=alpha,
        complete=complete,
        errors=errors,
        baseline=base_outcome,
        patched=patched_outcome,
        transitions=task_transitions(base_outcome.evidence, patched_outcome.evidence),
        harness_fingerprint=patched_spec.fingerprint(),
    )


def group_advantages(scores: Sequence[PatchScore]) -> list[float]:
    """Within-group normalised advantages over the $K$ patches of one packet.

    Algorithm 1 step 11. A group whose rewards are identical -- every patch
    illegal, or every patch inert -- yields zeros rather than a division by zero,
    which is the correct gradient: nothing in the group distinguishes its members.
    """
    from duet.train.grpo import normalise_advantages

    return normalise_advantages([score.reward for score in scores])


__all__ = [
    "DEFAULT_ALPHA",
    "BaselineCache",
    "BatchOutcome",
    "PairOutcome",
    "PatchScore",
    "RolloutSettings",
    "group_advantages",
    "run_pair",
    "score_patch",
    "summarise_batch",
    "task_transitions",
]

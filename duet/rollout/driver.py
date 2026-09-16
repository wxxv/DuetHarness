"""Drivers that pump an episode with a sampler.

`run_episode` is the loop Phase-E reward and evaluation share. Phase-P will not
use it, because there Tinker owns sampling and drives the same episode object
through an `Env` adapter -- which is the point of keeping the episode passive.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Awaitable, Callable, Iterable, Sequence

from duet.envs.registry import Task
from duet.harness.spec import HarnessSpec
from duet.rollout.episode import Decision, Episode, EpisodeFinished
from duet.rollout.sampler import Sampler
from duet.rollout.trajectory import END_ERROR, END_SAMPLER_STOPPED, Trajectory

#: Hard ceiling on sampler calls per episode, independent of the harness budget.
#: The episode already bounds env steps, blocks and reprompt streaks; this is the
#: outer guard for the case where a patch disables all three at once.
MAX_TURNS_PER_EPISODE = 64

_log = logging.getLogger(__name__)


async def run_episode(
    task: Task,
    spec: HarnessSpec,
    env: Any,
    sampler: Sampler,
    *,
    token_counter: Callable[[list[dict[str, Any]]], int] | None = None,
    max_context_tokens: int | None = None,
) -> Trajectory:
    """Run one episode to completion and return its trajectory.

    Infrastructure failures are recorded on the trajectory rather than raised, so
    a single flaky episode cannot abort a whole batch. Callers that need to
    distinguish a genuine task failure from a broken run should read
    `end_reason == "error"`.
    """
    episode = Episode(
        task,
        spec,
        env,
        token_counter=token_counter,
        max_context_tokens=max_context_tokens,
    )
    try:
        state = await episode.start()
        turns = 0
        while isinstance(state, Decision):
            if turns >= MAX_TURNS_PER_EPISODE:
                state = episode.abort(END_SAMPLER_STOPPED)
                break
            turns += 1
            sampled = await sampler.sample(state.messages)
            state = await episode.submit(
                sampled.text,
                prompt_tokens=sampled.prompt_tokens,
                completion_tokens=sampled.completion_tokens,
                sample_seconds=sampled.seconds,
            )
        assert isinstance(state, EpisodeFinished)
        return state.trajectory
    except Exception as exc:  # noqa: BLE001 - recorded, not swallowed
        episode.trajectory.end_reason = END_ERROR
        episode.trajectory.error = f"{type(exc).__name__}: {exc}"
        return episode.trajectory
    finally:
        # Releasing the slot is best effort. It runs outside the `except` above,
        # so letting it raise would break this function's contract and discard a
        # trajectory that is already decided. A lease the client fails to return
        # is reclaimed by the service when it expires.
        try:
            await episode.aclose()
        except Exception as exc:  # noqa: BLE001
            _log.warning("could not release env slot for goal %s: %s", task.goal_index, exc)


async def run_batch(
    tasks: Sequence[Task],
    spec: HarnessSpec,
    env: Any,
    sampler: Sampler,
    *,
    concurrency: int = 8,
    token_counter: Callable[[list[dict[str, Any]]], int] | None = None,
    max_context_tokens: int | None = None,
    on_finish: Callable[[Trajectory], None] | None = None,
) -> list[Trajectory]:
    """Run a batch of tasks under one harness, preserving input order.

    This is the primitive Phase-E's paired-batch reward is built from: an
    evidence batch and its transfer batch are each one call, and the empirical
    performance $J_B$ is the mean reward over the returned trajectories.
    """
    gate = asyncio.Semaphore(max(1, concurrency))
    results: list[Trajectory | None] = [None] * len(tasks)

    async def one(index: int, task: Task) -> None:
        async with gate:
            trajectory = await run_episode(
                task,
                spec,
                env,
                sampler,
                token_counter=token_counter,
                max_context_tokens=max_context_tokens,
            )
        results[index] = trajectory
        if on_finish is not None:
            on_finish(trajectory)

    await asyncio.gather(*(one(i, task) for i, task in enumerate(tasks)))
    return [trajectory for trajectory in results if trajectory is not None]


def batch_performance(trajectories: Iterable[Trajectory]) -> float:
    """$J_B$: mean task reward over a batch. Errored episodes count as zero."""
    values = [trajectory.reward for trajectory in trajectories]
    return sum(values) / len(values) if values else 0.0


def batch_success_rate(trajectories: Iterable[Trajectory]) -> float:
    values = [1.0 if trajectory.success else 0.0 for trajectory in trajectories]
    return sum(values) / len(values) if values else 0.0


__all__ = [
    "MAX_TURNS_PER_EPISODE",
    "batch_performance",
    "batch_success_rate",
    "run_batch",
    "run_episode",
]

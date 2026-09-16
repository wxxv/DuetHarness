"""The harness-wrapped episode, as a state machine that never samples.

This is the single most reused piece of the system, so it deliberately does not
own a model. It hands out a `Decision` (the messages to sample from) and takes
back the text that came out. Whoever samples is somebody else's problem, which is
what lets the same episode logic serve three callers that sample very
differently:

* Phase-P training, where Tinker's RL loop owns token-level sampling and drives
  the episode through a thin `Env` adapter;
* Phase-E reward, which re-runs whole batches under a frozen policy to measure a
  patch's gain;
* evaluation, which runs a fixed (policy, harness) pair over a split.

Had sampling been inlined here, Phase-E would have needed its own copy of the
episode and the two would have drifted -- which is exactly the failure mode that
makes a measured patch gain untrustworthy.

It is likewise benchmark-agnostic, for the same reason: one state machine, and a
`BenchmarkAdapter` for the two things that genuinely differ between environments
-- the action language and the shape of an observation. The adapter comes off the
env client, so a client and an adapter from different benchmarks cannot be paired
by accident.

Lifecycle, with the five hook points in position. A benchmark whose adapter omits
a point simply never fires it -- `on_before_commit` has no meaning where there is
no single committing action:

    open session
    on_episode_start   -> guidance folded into the system message
    loop:
      on_before_decision  -> guidance / observation rewrite, then sample
      parse action
      on_before_action    -> normalise, or block and re-ask without an env step
      on_before_commit    -> same, but only for a terminal commit
      env.step
      on_after_feedback   -> compress or annotate what the policy reads next
"""

from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

from duet.envs.registry import Task
from duet.harness.context import build_context, build_history
from duet.harness.hooks import (
    HARD_MAX_BLOCKS,
    hard_max_steps,
    HOOK_ON_AFTER_FEEDBACK,
    HOOK_ON_BEFORE_ACTION,
    HOOK_ON_BEFORE_COMMIT,
    HOOK_ON_BEFORE_DECISION,
    HOOK_ON_EPISODE_START,
)
from duet.harness.runtime import HarnessRuntime
from duet.harness.spec import HarnessSpec
from duet.rollout.adapter import BenchmarkAdapter, fit_text
from duet.rollout.trajectory import (
    END_CONTEXT_BUDGET,
    END_STEP_BUDGET,
    END_UNRECOGNISED,
    Trajectory,
    Turn,
)

Message = dict[str, Any]


class EnvHandle(Protocol):
    """The slice of the env client an episode needs."""

    #: Binds the client to its benchmark's action language.
    adapter: BenchmarkAdapter

    async def open_session(self, goal_index: int) -> Any: ...
    async def step(self, session_id: str, action: str) -> Any: ...
    async def close_session(self, session_id: str) -> None: ...


@dataclass
class Decision:
    """A prompt the caller should sample one action from."""

    messages: list[Message]
    turn_index: int
    prompt_tokens: int | None = None


@dataclass
class EpisodeFinished:
    """The episode is over; nothing more to sample."""

    trajectory: Trajectory


@dataclass
class _State:
    session_id: str = ""
    #: The adapter's observation object, whatever that benchmark's is.
    observation: Any = None
    turn: int = 0
    env_steps: int = 0
    blocks_used: int = 0
    unrecognised: int = 0
    unrecognised_streak: int = 0
    stall_streak: int = 0
    actions: list[str] = field(default_factory=list)
    action_types: Counter[str] = field(default_factory=Counter)
    #: One adapter-supplied label per observation seen, in order.
    observation_kinds: list[str] = field(default_factory=list)
    #: Completed (user content shown, assistant reply) pairs. Storing what was
    #: actually shown, rather than re-deriving it, is what keeps the replayed
    #: history identical to the prompt the policy answered -- including any
    #: observation a hook rewrote.
    exchanges: list[tuple[str, str]] = field(default_factory=list)
    #: User content assembled for the decision currently in flight.
    pending_user: str = ""
    system_message: str = ""
    pending_observation: str = ""
    pending_notes: list[str] = field(default_factory=list)


class Episode:
    """One episode of one task under one harness."""

    def __init__(
        self,
        task: Task,
        spec: HarnessSpec,
        env: EnvHandle,
        *,
        adapter: BenchmarkAdapter | None = None,
        token_counter: Callable[[list[Message]], int] | None = None,
        max_context_tokens: int | None = None,
    ) -> None:
        self.task = task
        self.spec = spec
        self.env = env
        self.adapter = adapter if adapter is not None else env.adapter
        self.runtime = HarnessRuntime(spec)
        self._token_counter = token_counter
        self._max_context_tokens = max_context_tokens

        self._hook_names = frozenset(self.adapter.hook_names)
        #: Gates fired between the parsed action and the env step, in order.
        self._action_gates = tuple(
            hook
            for hook in (HOOK_ON_BEFORE_ACTION, HOOK_ON_BEFORE_COMMIT)
            if hook in self._hook_names
        )

        # A harness validated against one benchmark's bounds, run against another
        # environment, silently produces a plausible-looking number: WebShop's
        # `max_steps: 15` starves an ALFWorld room, and ALFWorld's 50 clamps back
        # to 30 here. Both are configuration mistakes worth naming, and the most
        # likely one is pointing `--harness` at another run's best harness.
        if spec.benchmark != self.adapter.name:
            raise ValueError(
                f"harness {spec.name!r} is for benchmark {spec.benchmark!r} but the "
                f"environment is {self.adapter.name!r}"
            )

        self.max_steps = min(int(spec.param("max_steps")), hard_max_steps(self.adapter.name))
        self.max_blocks = min(int(spec.param("max_blocks")), HARD_MAX_BLOCKS)
        self.max_obs_chars = int(spec.param("max_obs_chars"))
        self.max_history_turns = int(spec.param("max_history_turns"))
        self.max_unrecognised_streak = int(spec.param("max_unrecognised_streak"))

        self._state = _State()
        self._started = time.perf_counter()
        self.trajectory = Trajectory(
            goal_index=task.goal_index,
            benchmark=self.adapter.name,
            instruction_text=task.instruction_text,
            harness_name=spec.name,
            harness_fingerprint=spec.fingerprint(),
        )
        self._finished = False

    # -- public interface ----------------------------------------------------

    async def start(self) -> Decision | EpisodeFinished:
        handle = await self.env.open_session(self.task.goal_index)
        state = self._state
        state.session_id = handle.session_id
        observation = self.adapter.observation_of(handle)
        state.observation = observation
        state.observation_kinds.append(self.adapter.observation_kind(observation))

        guidance: list[str] = []
        if self._fires(HOOK_ON_EPISODE_START):
            guidance = [
                effect["message"]
                for effect in self.runtime.fire(
                    HOOK_ON_EPISODE_START, self._context(HOOK_ON_EPISODE_START)
                )
                if effect["kind"] == "inject_guidance"
            ]
        state.system_message = "\n\n".join([self.adapter.action_protocol, *guidance])
        state.pending_observation = self.adapter.observation_text(
            observation, max_chars=self.max_obs_chars
        )
        return self._decide()

    async def submit(
        self,
        raw_response: str,
        *,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        sample_seconds: float = 0.0,
    ) -> Decision | EpisodeFinished:
        """Feed back one sampled action and advance the episode."""
        if self._finished:
            return EpisodeFinished(self.trajectory)
        state = self._state
        turn = Turn(
            index=state.turn,
            raw_response=raw_response,
            action=None,
            action_type=None,
            action_recognised=False,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            sample_seconds=sample_seconds,
        )
        self.trajectory.prompt_tokens += prompt_tokens
        self.trajectory.completion_tokens += completion_tokens

        action = self.adapter.parse_action(raw_response)
        turn.action = action
        turn.action_type = self.adapter.action_type(action)

        # An unparseable response never reaches the environment, so it costs a
        # turn but no env step. It still counts as unrecognised, which is what
        # the streak guard and the evidence packet care about.
        if action is None:
            return self._reprompt(turn, self.adapter.unparseable_message, unrecognised=True)

        blocked = self._run_action_gates(turn, action)
        if blocked is not None:
            return blocked
        action = turn.action or action

        return await self._step_env(turn, action)

    async def aclose(self) -> None:
        if self._state.session_id:
            await self.env.close_session(self._state.session_id)
            self._state.session_id = ""

    def abort(self, end_reason: str) -> EpisodeFinished:
        """End the episode without a commit, e.g. on a budget overrun."""
        return self._finish(end_reason)

    # -- lifecycle steps -----------------------------------------------------

    def _fires(self, hook: str) -> bool:
        """Whether the benchmark has this lifecycle point and hooks sit on it."""
        return hook in self._hook_names and self.runtime.has_hooks(hook)

    def _run_action_gates(self, turn: Turn, action: str) -> Decision | EpisodeFinished | None:
        """Fire on_before_action, then on_before_commit for a terminal commit."""
        state = self._state
        is_commit = self.adapter.is_commit(action)

        for hook in self._action_gates:
            if hook == HOOK_ON_BEFORE_COMMIT and not is_commit:
                continue
            if not self.runtime.has_hooks(hook):
                continue
            effects = self.runtime.fire(hook, self._context(hook, action=action))
            turn.effects.setdefault(hook, []).extend(effects)
            for effect in effects:
                if effect["kind"] == "normalize_action":
                    action = effect["action"]
                    turn.action = action
                    turn.action_type = self.adapter.action_type(action)
                    is_commit = self.adapter.is_commit(action)
                elif effect["kind"] == "block_and_reprompt":
                    # Once the block budget is spent the action is let through
                    # rather than blocked again: a hook that always blocks would
                    # otherwise deadlock the episode into a reprompt loop.
                    if state.blocks_used >= self.max_blocks:
                        continue
                    state.blocks_used += 1
                    turn.blocked = True
                    turn.block_message = effect["message"]
                    return self._reprompt(turn, effect["message"], unrecognised=False)
        return None

    async def _step_env(self, turn: Turn, action: str) -> Decision | EpisodeFinished:
        state = self._state
        env_started = time.perf_counter()
        outcome = await self.env.step(state.session_id, action)
        turn.env_seconds = time.perf_counter() - env_started

        state.env_steps += 1
        self.trajectory.env_steps = state.env_steps
        previous_text = (
            self.adapter.observation_text(state.observation) if state.observation is not None else ""
        )
        observation = self.adapter.observation_of(outcome)
        observation_text = self.adapter.observation_text(observation)
        state.observation = observation
        state.observation_kinds.append(self.adapter.observation_kind(observation))
        state.actions.append(action)
        if turn.action_type:
            state.action_types[turn.action_type] += 1

        turn.action_recognised = outcome.action_recognised
        turn.observation = observation_text
        turn.page_type = self.adapter.observation_kind(observation)
        turn.reward = outcome.reward
        turn.done = outcome.done

        if outcome.action_recognised:
            state.unrecognised_streak = 0
        else:
            state.unrecognised += 1
            state.unrecognised_streak += 1
        state.stall_streak = state.stall_streak + 1 if observation_text == previous_text else 0

        state.exchanges.append((state.pending_user, turn.raw_response))
        state.turn += 1
        self.trajectory.turns.append(turn)

        if outcome.done:
            self.trajectory.reward = outcome.reward
            self.trajectory.success = self.adapter.is_success(outcome.reward)
            self.trajectory.verifier_info = dict(outcome.verbose_info)
            return self._finish(self.adapter.terminal_end_reason)

        # An environment that reports a terminal observation without `done` is a
        # runtime surprise; treat it as terminal anyway so the loop cannot spin.
        if self.adapter.is_terminal(observation):
            return self._finish(self.adapter.terminal_end_reason)

        rendered = self.adapter.observation_text(observation, max_chars=self.max_obs_chars)
        notes: list[str] = []
        if self._fires(HOOK_ON_AFTER_FEEDBACK):
            effects = self.runtime.fire(
                HOOK_ON_AFTER_FEEDBACK, self._context(HOOK_ON_AFTER_FEEDBACK, action=action)
            )
            turn.effects.setdefault(HOOK_ON_AFTER_FEEDBACK, []).extend(effects)
            for effect in effects:
                if effect["kind"] == "transform_context":
                    rendered = self._truncate(effect["observation"])
                elif effect["kind"] == "inject_guidance":
                    notes.append(effect["message"])
        state.pending_observation = rendered
        state.pending_notes = notes

        if state.env_steps >= self.max_steps:
            return self._finish(END_STEP_BUDGET)
        if self.max_unrecognised_streak and state.unrecognised_streak >= self.max_unrecognised_streak:
            return self._finish(END_UNRECOGNISED)
        return self._decide()

    def _reprompt(self, turn: Turn, message: str, *, unrecognised: bool) -> Decision | EpisodeFinished:
        """Re-ask without touching the environment."""
        state = self._state
        if unrecognised:
            state.unrecognised += 1
            state.unrecognised_streak += 1
        state.exchanges.append((state.pending_user, turn.raw_response))
        state.turn += 1
        self.trajectory.turns.append(turn)
        state.pending_observation = (
            self.adapter.observation_text(state.observation, max_chars=self.max_obs_chars)
            if state.observation is not None
            else ""
        )
        state.pending_notes = [message]
        if self.max_unrecognised_streak and state.unrecognised_streak >= self.max_unrecognised_streak:
            return self._finish(END_UNRECOGNISED)
        # A reprompt burns no env step, so the step budget cannot stop the loop.
        # The turn ceiling below does: blocks are capped by `max_blocks` and
        # unparseable output by the streak guard, so this only catches the case
        # where both are disabled.
        if state.turn >= self.max_steps + self.max_blocks + 4:
            return self._finish(END_STEP_BUDGET)
        return self._decide()

    def _decide(self) -> Decision | EpisodeFinished:
        state = self._state
        notes = list(state.pending_notes)
        observation = state.pending_observation

        if self._fires(HOOK_ON_BEFORE_DECISION):
            effects = self.runtime.fire(
                HOOK_ON_BEFORE_DECISION, self._context(HOOK_ON_BEFORE_DECISION)
            )
            if self.trajectory.turns:
                self.trajectory.turns[-1].effects.setdefault(HOOK_ON_BEFORE_DECISION, []).extend(
                    effects
                )
            for effect in effects:
                if effect["kind"] == "transform_context":
                    observation = self._truncate(effect["observation"])
                elif effect["kind"] == "inject_guidance":
                    notes.append(effect["message"])

        state.pending_user = self._user_content(observation, notes)
        messages = self._render()
        prompt_tokens = self._token_counter(messages) if self._token_counter else None
        if (
            prompt_tokens is not None
            and self._max_context_tokens is not None
            and prompt_tokens > self._max_context_tokens
        ):
            return self._finish(END_CONTEXT_BUDGET)
        return Decision(messages=messages, turn_index=state.turn, prompt_tokens=prompt_tokens)

    def _finish(self, end_reason: str) -> EpisodeFinished:
        self._finished = True
        self.trajectory.end_reason = end_reason
        self.trajectory.env_steps = self._state.env_steps
        self.trajectory.hook_stats = self.runtime.stats.to_dict()
        self.trajectory.wall_seconds = time.perf_counter() - self._started
        return EpisodeFinished(self.trajectory)

    # -- rendering -----------------------------------------------------------

    def _user_content(self, observation: str, notes: list[str]) -> str:
        """The user turn for the next decision.

        The instruction is repeated into the first turn rather than left to the
        observation text: WebShop's index page happens to include it, but later
        pages do not, and after truncation the first turn is what survives.
        """
        body: list[str] = []
        if not self._state.exchanges:
            body.append(self.adapter.instruction_line(self.task.instruction_text))
        if observation:
            body.append(f"Observation:\n{observation}")
        body.extend(notes)
        body.append("What is your next action?")
        return "\n\n".join(body)

    def _render(self) -> list[Message]:
        """Replay the conversation exactly as the policy saw it, then ask again.

        Truncation drops from the middle, never the ends: the first exchange
        carries the instruction, and the most recent ones carry the state the next
        action depends on.
        """
        state = self._state
        messages: list[Message] = [{"role": "system", "content": state.system_message}]

        head = state.exchanges
        tail: list[tuple[str, str]] = []
        dropped = 0
        if self.max_history_turns and len(state.exchanges) > self.max_history_turns:
            head = state.exchanges[:1]
            keep_tail = self.max_history_turns - 1
            tail = state.exchanges[-keep_tail:] if keep_tail > 0 else []
            dropped = len(state.exchanges) - len(head) - len(tail)

        for user_content, assistant_content in head:
            messages.append({"role": "user", "content": user_content})
            messages.append({"role": "assistant", "content": assistant_content})
        if dropped:
            messages.append(
                {"role": "user", "content": f"[{dropped} earlier turn(s) omitted to stay within context.]"}
            )
        for user_content, assistant_content in tail:
            messages.append({"role": "user", "content": user_content})
            messages.append({"role": "assistant", "content": assistant_content})

        messages.append({"role": "user", "content": state.pending_user})
        return messages

    def _truncate(self, text: str) -> str:
        """Fit text a hook supplied. An adapter fits its own rendering instead."""
        return fit_text(text, self.max_obs_chars)

    # -- hook context --------------------------------------------------------

    def _context(self, hook: str, action: str | None = None) -> dict[str, Any]:
        state = self._state
        observation = state.observation
        return build_context(
            hook=hook,
            instruction_text=self.task.instruction_text,
            observation=(
                self.adapter.observation_context(observation) if observation is not None else None
            ),
            action=(
                self.adapter.action_context(action, observation) if action is not None else None
            ),
            history=build_history(
                turn=state.turn,
                actions=state.actions,
                action_types=state.action_types,
                extra=self.adapter.history_context(state.observation_kinds),
                unrecognised=state.unrecognised,
                unrecognised_streak=state.unrecognised_streak,
                blocked=state.blocks_used,
                stall_streak=state.stall_streak,
            ),
            budget={
                "max_steps": self.max_steps,
                "steps_used": state.env_steps,
                "steps_left": max(0, self.max_steps - state.env_steps),
                "max_blocks": self.max_blocks,
                "blocks_used": state.blocks_used,
                "blocks_left": max(0, self.max_blocks - state.blocks_used),
            },
            harness_state={
                "fired": dict(self.runtime.stats.fired),
                "effects": dict(self.runtime.stats.effects),
                "failures": dict(self.runtime.stats.failures),
                "overhead_ms": round(self.runtime.stats.overhead_ms, 2),
            },
            params=self.spec.params,
        )

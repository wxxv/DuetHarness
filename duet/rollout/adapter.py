"""The benchmark seam in the episode state machine.

The episode lifecycle -- open a session, orient, decide, mediate the action,
step, react to feedback -- is the same for every benchmark. Two things are not:
the *action language* (how a response becomes an action, and which actions the
environment will act on right now) and the *shape of an observation*. An adapter
owns exactly those two, which is what lets `episode.py` keep one state machine
instead of growing one per benchmark.

Adapters are stateless. The episode owns every piece of per-episode state and
hands the current observation back on each call, so a single instance is safe to
share across the concurrent episodes `run_batch` starts.

An adapter is reached through the env client rather than passed down the call
chain. A WebShop client with an ALFWorld adapter is not a configuration anyone
wants, so binding the two on the client makes the mismatch unrepresentable.
"""

from __future__ import annotations

from typing import Any, Mapping, Protocol, Sequence


def fit_text(text: str, max_chars: int | None) -> str:
    """Head-truncate an observation to a character budget, marking the cut.

    The one implementation of the cut, so that adapters fitting their own
    renderings and the episode fitting a hook's replacement text cannot drift
    into two different markers.

    `max_chars` bounds the text kept, not the string returned: the marker is added
    on top, so a truncated result runs over by its length. That is the convention
    the WebShop experiment ran under, and it is preserved rather than tightened.
    """
    if max_chars is None or len(text) <= max_chars:
        return text
    return text[:max_chars] + f"\n[observation truncated to {max_chars} characters]"


class BenchmarkAdapter(Protocol):
    """The benchmark-specific half of an episode."""

    #: Registry name of the benchmark this adapter serves.
    name: str

    #: Environment API documentation, prepended to every system message. This is
    #: not harness policy and so is not editable: without it the policy cannot
    #: interact at all, and every `delete_hook` ablation would collapse to zero
    #: reward for a reason that has nothing to do with the deleted hook.
    action_protocol: str

    #: Lifecycle points this benchmark actually fires. A benchmark with no single
    #: committing action omits `on_before_commit` rather than offering the editor
    #: a position whose hooks could never run.
    hook_names: tuple[str, ...]

    #: Shown to the policy when its response carries no parseable action.
    unparseable_message: str

    #: `end_reason` for an episode the environment itself declared over.
    terminal_end_reason: str

    #: Whether the environment's reward is a single bit. Declared here rather than
    #: inferred from a batch's rewards, because a shaped-reward batch in which
    #: every episode happened to score 0.0 or 1.0 would otherwise be reported as
    #: though partial credit did not exist -- and an all-zero batch, where the
    #: question "did anything get bought at all?" matters most, is exactly the
    #: case that inference gets wrong.
    binary_reward: bool

    #: Which keys of `trajectory_signals` are per-episode counts, and which are
    #: per-episode flags. Declared rather than inferred because the aggregators --
    #: the evidence packet the editor reads, and the eval report -- have to know
    #: whether to average a signal or take its rate, and they see only the numbers.
    #: Reporting a count as a rate would silently turn "4 searches" into "1.0".
    signal_counters: tuple[str, ...]
    signal_flags: tuple[str, ...]

    def instruction_line(self, instruction_text: str) -> str:
        """The task text as it appears in the opening user turn.

        A full sentence rather than a label, because benchmarks differ on whether
        their task text already reads as one: WebShop's is a bare request that
        wants introducing, ALFWorld's already says "Your task is to: ...".
        """
        ...

    def observation_of(self, payload: Any) -> Any:
        """Pull the observation out of a session handle or step outcome."""
        ...

    def parse_action(self, raw_response: str) -> str | None:
        """Extract one canonical action from a model response, or None."""
        ...

    def action_type(self, action: str | None) -> str | None:
        """A coarse label for per-turn accounting, or None."""
        ...

    def is_commit(self, action: str) -> bool:
        """Whether this action would end the episode by submitting an answer."""
        ...

    def is_admissible(self, action: str, observation: Any) -> bool:
        """Whether the environment would act on this action right now."""
        ...

    def action_context(self, action: str, observation: Any) -> dict[str, Any]:
        """The `ctx["action"]` block a hook reads."""
        ...

    def observation_text(self, observation: Any, *, max_chars: int | None = None) -> str:
        """The text the policy reads, fitted to a character budget.

        The adapter does the fitting rather than the episode, because what may be
        sacrificed is benchmark-specific. ALFWorld appends the admissible-command
        list and instructs the policy to choose from it, so a blind tail cut would
        remove the policy's only means of acting; it drops room prose instead.

        `max_chars=None` asks for the full text, which is what the episode records
        on the turn and compares between turns to detect a stalled episode.
        """
        ...

    def observation_kind(self, observation: Any) -> str:
        """A short label for this observation, tracked across the episode."""
        ...

    def observation_context(self, observation: Any) -> dict[str, Any]:
        """The `ctx["observation"]` block a hook reads."""
        ...

    def history_context(self, kinds: Sequence[str]) -> Mapping[str, Any]:
        """Benchmark-specific additions to `ctx["history"]`."""
        ...

    def trajectory_signals(self, turns: Sequence[Any]) -> Mapping[str, Any]:
        """Benchmark-specific counters over a finished episode.

        What the editor is shown about *how* the policy spent an episode, beyond
        the generic counts of turns, repeats and refusals. WebShop reports its two
        verbs and whether a product page was ever opened; ALFWorld reports its own,
        including how much of the budget went on commands that only look around.

        Keys must appear in `signal_counters` or `signal_flags`, or the aggregators
        will not know what to do with them.
        """
        ...

    def is_terminal(self, observation: Any) -> bool:
        """Whether this observation ends the episode even without `done`."""
        ...

    def is_success(self, reward: float) -> bool:
        """Whether a terminal reward counts as task success."""
        ...


__all__ = ["BenchmarkAdapter"]

"""The five hook points, their effects, and the tunable parameters.

This module is the contract between the editor's action space and the episode
runtime. It holds no logic beyond validation so that both the sandbox (which
checks a hook before installing it) and the episode (which consumes the hook's
return value) agree on one definition.
"""

from __future__ import annotations

from typing import Any

HOOK_ON_EPISODE_START = "on_episode_start"
HOOK_ON_BEFORE_DECISION = "on_before_decision"
HOOK_ON_BEFORE_ACTION = "on_before_action"
HOOK_ON_AFTER_FEEDBACK = "on_after_feedback"
HOOK_ON_BEFORE_COMMIT = "on_before_commit"

#: Ordered by position in the episode lifecycle.
HOOK_NAMES: tuple[str, ...] = (
    HOOK_ON_EPISODE_START,
    HOOK_ON_BEFORE_DECISION,
    HOOK_ON_BEFORE_ACTION,
    HOOK_ON_AFTER_FEEDBACK,
    HOOK_ON_BEFORE_COMMIT,
)

# Effect kinds, keyed by the hook that may emit them.
#
# `update_memory` from the method write-up has no effect kind: hooks share a
# per-episode scratch dict (`nb`) and mutate it directly, which is strictly more
# general than an effect that only writes memory. `allocate_budget` is likewise
# absent by design -- a hook that could widen its own step budget at runtime
# would break the uniform hard budget, so budget changes go through the
# patch-time `set_param` action, which is range-checked.
EFFECT_KINDS: dict[str, frozenset[str]] = {
    HOOK_ON_EPISODE_START: frozenset({"inject_guidance"}),
    HOOK_ON_BEFORE_DECISION: frozenset({"inject_guidance", "transform_context"}),
    HOOK_ON_BEFORE_ACTION: frozenset({"normalize_action", "block_and_reprompt"}),
    HOOK_ON_AFTER_FEEDBACK: frozenset({"inject_guidance", "transform_context"}),
    HOOK_ON_BEFORE_COMMIT: frozenset({"normalize_action", "block_and_reprompt"}),
}

#: Effects that carry free text shown to the policy.
TEXT_EFFECTS = frozenset({"inject_guidance", "block_and_reprompt"})
#: Effects that replace the observation the policy is about to read.
CONTEXT_EFFECTS = frozenset({"transform_context"})
#: Effects that replace the action about to reach the environment.
ACTION_EFFECTS = frozenset({"normalize_action"})

MAX_EFFECT_TEXT_CHARS = 900
MAX_EFFECT_OBSERVATION_CHARS = 8000
#: 200 covered WebShop/ALFWorld. DBBench's `normalize_action` rewrites SQL,
#: and a typical SELECT with a quoted table name already overruns that.
MAX_EFFECT_ACTION_CHARS = 2000


# Tunable harness parameters: name -> (type, minimum, maximum, default).
#
# Every `set_param` target must appear here. The bounds are what stop the editor
# from tuning the harness out of the shared budget: the episode additionally
# clamps step and block counts against the hard ceilings below, so raising
# `max_steps` to its maximum still cannot exceed the budget every method shares.
#
# This table is WebShop's, and is also the table every benchmark starts from.
# `BENCHMARK_PARAM_SPECS` narrows or widens individual entries per benchmark; the
# numbers here are pinned by the WebShop main experiment and must not move.
PARAM_SPECS: dict[str, tuple[type, Any, Any, Any]] = {
    "max_steps": (int, 4, 30, 15),
    "max_obs_chars": (int, 200, 8000, 2000),
    "max_history_turns": (int, 1, 30, 30),
    "max_blocks": (int, 0, 8, 3),
    # Consecutive actions the environment refuses to act on before the episode is
    # abandoned, so unparseable output cannot burn the whole step budget.
    # Zero disables the check.
    "max_unrecognised_streak": (int, 0, 10, 3),
}

#: Per-benchmark parameter overrides, merged over `PARAM_SPECS`.
#:
#: A budget is a property of the benchmark, not of the harness: an ALFWorld task
#: takes the policy through a room it has to search, so Harness-R1 gives it 50
#: steps where WebShop gets 20. Sharing one table across both would either
#: starve ALFWorld or hand WebShop a budget its own experiment never had.
#:
#: `max_obs_chars` is raised too, and for a reason specific to this benchmark:
#: ALFWorld appends the admissible-command list to every observation, and the
#: protocol tells the policy to choose from it. Measured across all 112 floor
#: plans the longest rendering is 1,887 characters, so WebShop's 2,000 leaves
#: almost no headroom, and the floor is lifted well clear of it so that no
#: setting the editor can reach truncates the list away.
#:
#: `max_history_turns` is raised for the same reason as `max_steps`, and carrying
#: WebShop's 30 across would have carried the number without its meaning. An
#: episode drops history only once it has run longer than the window, and
#: WebShop's ceiling on `max_steps` is 30, so there the window cannot be reached
#: even by an editor that raises the step budget to its maximum: 30 there *is*
#: "keep everything", and no WebShop episode on record exceeds 17 turns. Under a
#: 50-step budget the same 30 instead throws away what the policy saw in the
#: first two fifths of the episode -- in a benchmark whose tasks are searches of
#: a room, that is the memory of where it has already looked, and a milder form
#: of the `amnesiac` degradation used to damage this harness deliberately. The
#: floor stays at 1 so `amnesiac` and the editor keep the room to shorten it.
BENCHMARK_PARAM_SPECS: dict[str, dict[str, tuple[type, Any, Any, Any]]] = {
    "alfworld": {
        "max_steps": (int, 4, 50, 50),
        "max_obs_chars": (int, 2400, 12000, 4000),
        "max_history_turns": (int, 1, 50, 50),
    },
    # AgentBench's official `max_round` is 20. The hard ceiling matches it so a
    # patch cannot buy a longer episode than the number the benchmark publishes.
    "dbbench": {
        "max_steps": (int, 4, 20, 20),
        "max_obs_chars": (int, 200, 8000, 2000),
        "max_history_turns": (int, 1, 20, 20),
    },
}

#: Enforced outside the harness so no patch can widen the shared budget.
HARD_MAX_STEPS = 30
HARD_MAX_BLOCKS = 8

#: Per-benchmark step ceilings, defaulting to `HARD_MAX_STEPS`.
BENCHMARK_HARD_MAX_STEPS: dict[str, int] = {"alfworld": 50, "dbbench": 20}

#: The benchmark whose numbers the bare `PARAM_SPECS` table describes.
DEFAULT_BENCHMARK = "webshop"


def param_specs(benchmark: str = DEFAULT_BENCHMARK) -> dict[str, tuple[type, Any, Any, Any]]:
    """Tunable parameters as they apply to one benchmark."""
    specs = dict(PARAM_SPECS)
    specs.update(BENCHMARK_PARAM_SPECS.get(benchmark, {}))
    return specs


def hard_max_steps(benchmark: str = DEFAULT_BENCHMARK) -> int:
    """The step ceiling no patch can raise, for one benchmark."""
    return BENCHMARK_HARD_MAX_STEPS.get(benchmark, HARD_MAX_STEPS)


def default_params(benchmark: str = DEFAULT_BENCHMARK) -> dict[str, Any]:
    return {name: spec[3] for name, spec in param_specs(benchmark).items()}


def coerce_param(name: str, value: Any, *, benchmark: str = DEFAULT_BENCHMARK) -> Any:
    """Validate one `set_param` target, returning the coerced value."""
    specs = param_specs(benchmark)
    if name not in specs:
        raise ValueError(f"unknown harness parameter {name!r}; allowed: {sorted(specs)}")
    kind, low, high, _default = specs[name]
    if kind is int:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"parameter {name!r} must be an integer, got {type(value).__name__}")
        if isinstance(value, float) and not float(value).is_integer():
            raise ValueError(f"parameter {name!r} must be an integer, got {value!r}")
        coerced: Any = int(value)
    else:  # pragma: no cover - only ints are tunable today
        raise ValueError(f"parameter {name!r} has unsupported type {kind}")
    if not low <= coerced <= high:
        raise ValueError(f"parameter {name!r} must be within [{low}, {high}], got {coerced}")
    return coerced


def normalise_effect(hook: str, result: Any) -> dict[str, Any] | None:
    """Coerce a hook's return value into a legal effect, or None.

    Anything unrecognised collapses to None rather than raising: a hook that
    returns nonsense should be inert, not fatal to the episode.
    """
    if not isinstance(result, dict):
        return None
    allowed = EFFECT_KINDS.get(hook, frozenset())
    kind = str(result.get("kind") or "").strip()
    if kind not in allowed:
        return None

    if kind in TEXT_EFFECTS:
        message = _clean_text(result.get("message"), MAX_EFFECT_TEXT_CHARS)
        return {"kind": kind, "message": message} if message else None
    if kind in CONTEXT_EFFECTS:
        observation = result.get("observation")
        if not isinstance(observation, str) or not observation.strip():
            return None
        return {"kind": kind, "observation": observation[:MAX_EFFECT_OBSERVATION_CHARS]}
    if kind in ACTION_EFFECTS:
        action = _clean_text(result.get("action"), MAX_EFFECT_ACTION_CHARS)
        if not action:
            return None
        effect: dict[str, Any] = {"kind": kind, "action": action}
        message = _clean_text(result.get("message"), MAX_EFFECT_TEXT_CHARS)
        if message:
            effect["message"] = message
        return effect
    return None


def _clean_text(value: Any, limit: int) -> str:
    if not isinstance(value, str):
        return ""
    return " ".join(value.strip().split())[:limit]

"""Building the structured context a hook receives.

This module is the information boundary. A harness hook may see exactly what the
policy could see at the same moment -- the instruction text it was given, the
observation in front of it, its own action history, and the harness's own
bookkeeping -- and nothing else. The verifier's target (asin, required
attributes, required options, the numeric price ceiling as a field) never
appears, so a hook cannot short-circuit the task instead of improving how the
policy attempts it.

WebShop's price ceiling deserves a note, because it is a near miss. It is
written into `instruction_text` in words ("price lower than 80.00 dollars"), so
the policy can read it and a hook is welcome to parse it out of the same string.
What is withheld is the pre-parsed `price_upper` float, which is the form the
verifier uses. A hook that wants the budget has to earn it from text the policy
also had.

The `observation` and per-benchmark `history` blocks are assembled by the
benchmark adapter rather than here, so this module stays free of any one
environment's vocabulary. `build_context` is still the only sanctioned
constructor, and `assert_within_boundary` exists so the test suite can assert
the guarantee on real contexts rather than trusting review.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping

#: Keys that would reveal the verifier's target if they reached a hook. The set
#: is a superset of any one benchmark's gold fields, which is the safe direction:
#: a key no benchmark produces costs nothing, a missing one is a leak.
FORBIDDEN_CONTEXT_KEYS = frozenset(
    {
        "asin",
        "asins",
        "attributes",
        "goal",
        "goal_options",
        "gold",
        "gold_sql",
        "label",
        "options_gold",
        "price_upper",
        "product_category",
        "query",
        "reward",
        "rows",
        "sql",
        "success",
        "table_info",
        "target",
        "verifier_info",
        "weight",
        "answer_md5",
        "evaluation",
    }
)


def build_context(
    *,
    hook: str,
    instruction_text: str,
    observation: Mapping[str, Any] | None,
    action: Mapping[str, Any] | None,
    history: Mapping[str, Any],
    budget: Mapping[str, Any],
    harness_state: Mapping[str, Any],
    params: Mapping[str, Any],
) -> dict[str, Any]:
    """Assemble the hook context. Only policy-visible material goes in."""
    context: dict[str, Any] = {
        "hook": hook,
        "task": {"instruction_text": instruction_text},
        "action": dict(action) if action is not None else None,
        "observation": dict(observation) if observation is not None else None,
        "history": dict(history),
        "budget": dict(budget),
        "harness_state": dict(harness_state),
        "params": dict(params),
    }
    return context


def build_history(
    *,
    turn: int,
    actions: Iterable[str],
    action_types: Mapping[str, int],
    extra: Mapping[str, Any],
    unrecognised: int,
    unrecognised_streak: int,
    blocked: int,
    stall_streak: int,
) -> dict[str, Any]:
    """Trajectory-so-far statistics, all derived from what the policy did.

    `extra` is the adapter's benchmark-specific slice -- the per-step observation
    labels, under whatever name that benchmark calls them.
    """
    action_list = list(actions)
    return {
        "turn": turn,
        "actions": action_list,
        "last_action": action_list[-1] if action_list else None,
        "action_types": dict(action_types),
        **dict(extra),
        "repeated_actions": len(action_list) - len(set(action_list)),
        "unrecognised_actions": unrecognised,
        "unrecognised_streak": unrecognised_streak,
        "blocked_actions": blocked,
        #: Consecutive steps whose observation did not change; the standard
        #: signal that the policy is stuck cycling.
        "stall_streak": stall_streak,
    }


def assert_within_boundary(context: Any, *, path: str = "ctx") -> None:
    """Raise if a context carries a key that reveals the verifier's target.

    Walks nested dicts and lists, because a leak is just as harmful one level
    down. `task.instruction_text` is allowed by construction: it is the prompt
    the policy was given.
    """
    if isinstance(context, dict):
        for key, value in context.items():
            if isinstance(key, str) and key.lower() in FORBIDDEN_CONTEXT_KEYS:
                raise AssertionError(f"{path}.{key} crosses the information boundary")
            assert_within_boundary(value, path=f"{path}.{key}")
    elif isinstance(context, (list, tuple)):
        for index, value in enumerate(context):
            assert_within_boundary(value, path=f"{path}[{index}]")

"""The information boundary, locked down.

A harness hook must not be able to read the verifier's target. If it could, the
editor's best move would be to write a hook that recognises the gold product
directly, and every reported gain would be leakage rather than a better way of
running the policy. The guarantee is enforced in three independent places, and
all three are checked here:

1. the wire -- the env service never sends gold to the loop process;
2. the constructor -- `build_context` only assembles policy-visible fields;
3. the runtime -- real contexts from a real episode carry no forbidden key.

Layer 3 is the one that catches regressions: it exercises every hook point of a
full episode and inspects what the hooks were actually handed, so a future field
added to the context is caught even if nobody remembers this file exists.
"""

from __future__ import annotations

import ast
import inspect
import json

import pytest

from duet.envs.webshop import backend as backend_module
from duet.envs.webshop import types as wire_types
from duet.envs.webshop.tasks import GOLD_FIELDS, TaskRef, load_split
from duet.harness.context import FORBIDDEN_CONTEXT_KEYS, assert_within_boundary, build_context
from duet.harness.hooks import HOOK_NAMES
from duet.harness.patch import Patch, apply_patch
from duet.rollout.driver import run_episode
from duet.rollout.sampler import ScriptedSampler
from tests.fake_env import GOLD

# A hook that records every context it is handed, installed at all five points so
# one episode yields real contexts from the whole lifecycle.
SPY = '''
def hook(ctx, nb):
    seen = nb.get("seen")
    if seen is None:
        seen = []
        nb["seen"] = seen
    seen.append(ctx)
    return None
'''.strip()


# -- layer 1: the wire -------------------------------------------------------


def test_wire_types_carry_no_gold_field():
    """`Page` and `SessionHandle` are all the loop sees mid-episode."""
    for name in ("Page", "SessionHandle"):
        fields = set(getattr(wire_types, name).__dataclass_fields__)
        assert not fields & GOLD_FIELDS, f"{name} exposes {fields & GOLD_FIELDS}"


def test_step_outcome_confines_gold_to_the_terminal_verifier_payload():
    # `verbose_info` is gold-derived on purpose -- it is the verifier's own
    # breakdown -- so the contract is that it is only ever populated once the
    # episode is over and no hook can still fire.
    fields = set(wire_types.StepOutcome.__dataclass_fields__)
    assert "verbose_info" in fields
    assert not (fields - {"verbose_info"}) & GOLD_FIELDS


def _payload_keys(function_name: str) -> set[str]:
    """String keys of every dict literal one backend method builds.

    Structural rather than textual: the point is to pin down what the service can
    put on the wire, and a grep over the source would trip over `goal_index` and
    `self.server.goals`, which are both fine.
    """
    module = ast.parse(inspect.getsource(backend_module))
    target = next(
        node
        for node in ast.walk(module)
        if isinstance(node, ast.FunctionDef) and node.name == function_name
    )
    keys: set[str] = set()
    for node in ast.walk(target):
        if isinstance(node, ast.Dict):
            for key in node.keys:
                if isinstance(key, ast.Constant) and isinstance(key.value, str):
                    keys.add(key.value)
    return keys


@pytest.mark.parametrize(
    ("method", "expected"),
    [
        ("open_session", {"session_id", "goal_index", "instruction_text", "page"}),
        ("step", {"page", "reward", "done", "action_recognised", "verbose_info"}),
    ],
)
def test_backend_puts_only_the_declared_fields_on_the_wire(method, expected):
    """The gold record sits in this process; the response schema is the gate.

    `SimServer.user_sessions[sid]["goal"]` holds the target asin and its required
    attributes right next to the backend. Nothing stops the backend from
    forwarding them except this schema, so the schema is asserted rather than
    trusted.
    """
    assert _payload_keys(method) == expected


# -- layer 2: the constructor ------------------------------------------------


def test_build_context_drops_anything_it_was_not_asked_for(task):
    context = build_context(
        hook="on_before_action",
        instruction_text=task.instruction_text,
        observation=None,
        action=None,
        history={},
        budget={},
        harness_state={},
        params={},
    )
    assert set(context) == {
        "hook",
        "task",
        "action",
        "observation",
        "history",
        "budget",
        "harness_state",
        "params",
    }
    assert set(context["task"]) == {"instruction_text"}


def test_the_boundary_assertion_actually_catches_a_leak():
    """A guard nobody has seen fail is a guard nobody should trust."""
    with pytest.raises(AssertionError, match="price_upper"):
        assert_within_boundary({"task": {"instruction_text": "x", "price_upper": 80.0}})
    with pytest.raises(AssertionError, match="asin"):
        assert_within_boundary({"observation": {"candidates": [{"asin": "B09ABCD001"}]}})
    with pytest.raises(AssertionError, match="attributes"):
        assert_within_boundary({"history": {"attributes": ["easy assemble"]}})


def test_every_gold_field_of_a_real_split_record_is_forbidden():
    """Whatever the data file carries, the context list must cover it."""
    record = load_split("dev")  # instruction + goal_index only
    assert set(record[0].__dataclass_fields__) == {"goal_index", "instruction_text", "split"}
    leaky = {field for field in GOLD_FIELDS if field not in {"name", "category", "product_category"}}
    assert leaky <= FORBIDDEN_CONTEXT_KEYS | {"query", "weight"}


# -- layer 3: the runtime ----------------------------------------------------


async def _episode_contexts(task: TaskRef, spec, env) -> list[dict]:
    """Run one full episode with a spy hook at every point; return the contexts."""
    actions = [
        {"type": "add_hook", "hook": hook, "hook_id": f"spy.{hook}", "code": SPY} for hook in HOOK_NAMES
    ]
    spied, _ = apply_patch(Patch.from_dict({"actions": actions}), spec)
    sampler = ScriptedSampler(
        ["search[small end table]", "click[b09abcd001]", "click[blue]", "click[buy now]"]
    )
    seen: list[dict] = []

    from duet.rollout.episode import Episode

    original = Episode.__init__

    def capture(self, *args, **kwargs):
        original(self, *args, **kwargs)
        seen.append(self.runtime.notebook)  # type: ignore[arg-type]

    Episode.__init__ = capture  # type: ignore[method-assign]
    try:
        await run_episode(task, spied, env, sampler)
    finally:
        Episode.__init__ = original  # type: ignore[method-assign]
    return list(seen[0].get("seen", []))


async def test_every_real_context_stays_inside_the_boundary(task, env, h0):
    contexts = await _episode_contexts(task, h0, env)
    assert len(contexts) >= 10, "the spy should have seen all five hook points fire"
    assert {ctx["hook"] for ctx in contexts} == set(HOOK_NAMES)
    for context in contexts:
        assert_within_boundary(context)


async def test_no_real_context_carries_verifier_output(task, env, h0):
    """The complement of the key check: no trace of the verifier's judgement.

    Searching contexts for the gold *values* would prove nothing, because they
    legitimately appear on screen -- the target asin is a clickable in the search
    results, its attributes are words in the product name, and the price ceiling
    is spelled out in the instruction the policy reads. What must never appear is
    any signal of which candidate the verifier will accept: its per-component
    breakdown, the reward, or the episode's success.
    """
    contexts = await _episode_contexts(task, h0, env)
    for context in contexts:
        blob = json.dumps(context, default=str)
        for marker in ("r_type", "r_att", "r_option", "r_price", "verbose_info"):
            assert marker not in blob, f"{marker} reached a hook context"


async def test_the_verifier_breakdown_reaches_the_trajectory_but_no_hook(task, env, h0):
    """Gold-derived scoring has to land somewhere: the trajectory, not a hook."""
    sampler = ScriptedSampler(
        ["search[small end table]", "click[b09abcd001]", "click[blue]", "click[buy now]"]
    )
    trajectory = await run_episode(task, h0, env, sampler)
    assert trajectory.success
    assert set(trajectory.verifier_info) >= {"r_type", "r_att", "r_option", "r_price"}
    assert_within_boundary(trajectory.runtime_signals(), path="signals")


async def test_a_hook_cannot_reach_gold_through_the_notebook(task, env, h0):
    """The notebook is shared between hooks, but only hooks write to it."""
    contexts = await _episode_contexts(task, h0, env)
    for context in contexts:
        assert "notebook" not in context
        assert "nb" not in context

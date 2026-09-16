"""HarnessRuntime: compilation, firing order, short-circuiting, accounting."""

from __future__ import annotations

import pytest

from duet.harness.hooks import (
    HOOK_ON_BEFORE_ACTION,
    HOOK_ON_EPISODE_START,
    PARAM_SPECS,
    coerce_param,
    default_params,
    normalise_effect,
)
from duet.harness.runtime import HarnessRuntime
from duet.harness.sandbox import HookCompileError
from duet.harness.spec import HarnessSpec, HookEntry

GUIDANCE = 'def hook(ctx, nb):\n    return {"kind": "inject_guidance", "message": "%s"}\n'
BLOCK = 'def hook(ctx, nb):\n    return {"kind": "block_and_reprompt", "message": "%s"}\n'
NORMALISE = 'def hook(ctx, nb):\n    return {"kind": "normalize_action", "action": "%s"}\n'


def _spec(*entries: HookEntry) -> HarnessSpec:
    return HarnessSpec(name="test", hooks=entries, params=default_params())


def test_a_spec_with_a_bad_hook_fails_at_construction_not_mid_episode():
    spec = _spec(HookEntry(hook_id="bad", hook=HOOK_ON_EPISODE_START, code="import os\n"))
    with pytest.raises(HookCompileError):
        HarnessRuntime(spec)


def test_effects_come_back_in_installation_order():
    runtime = HarnessRuntime(
        _spec(
            HookEntry(hook_id="a", hook=HOOK_ON_EPISODE_START, code=GUIDANCE % "A"),
            HookEntry(hook_id="b", hook=HOOK_ON_EPISODE_START, code=GUIDANCE % "B"),
        )
    )
    effects = runtime.fire(HOOK_ON_EPISODE_START, {})
    assert [e["message"] for e in effects] == ["A", "B"]
    assert [e["hook_id"] for e in effects] == ["a", "b"]


def test_a_block_short_circuits_later_hooks_at_the_same_point():
    # Once the action will not happen, a later opinion about it is meaningless,
    # and running it anyway would let a normalisation apply to a dead action.
    runtime = HarnessRuntime(
        _spec(
            HookEntry(hook_id="blocker", hook=HOOK_ON_BEFORE_ACTION, code=BLOCK % "stop"),
            HookEntry(hook_id="later", hook=HOOK_ON_BEFORE_ACTION, code=NORMALISE % "search[x]"),
        )
    )
    effects = runtime.fire(HOOK_ON_BEFORE_ACTION, {})
    assert [e["kind"] for e in effects] == ["block_and_reprompt"]
    assert runtime.stats.fired[HOOK_ON_BEFORE_ACTION] == 1
    assert "later" not in runtime.stats.per_hook_effects


def test_a_normalisation_does_not_short_circuit():
    runtime = HarnessRuntime(
        _spec(
            HookEntry(hook_id="first", hook=HOOK_ON_BEFORE_ACTION, code=NORMALISE % "search[a]"),
            HookEntry(hook_id="second", hook=HOOK_ON_BEFORE_ACTION, code=NORMALISE % "search[b]"),
        )
    )
    effects = runtime.fire(HOOK_ON_BEFORE_ACTION, {})
    assert [e["action"] for e in effects] == ["search[a]", "search[b]"]


def test_stats_separate_firing_from_effects_from_failures():
    runtime = HarnessRuntime(
        _spec(
            HookEntry(hook_id="silent", hook=HOOK_ON_EPISODE_START, code="def hook(ctx, nb):\n    return None\n"),
            HookEntry(hook_id="loud", hook=HOOK_ON_EPISODE_START, code=GUIDANCE % "hello"),
            HookEntry(
                hook_id="broken",
                hook=HOOK_ON_EPISODE_START,
                code='def hook(ctx, nb):\n    return ctx["missing"]["deeper"]\n',
            ),
        )
    )
    runtime.fire(HOOK_ON_EPISODE_START, {})
    stats = runtime.stats.to_dict()
    assert stats["fired"] == {HOOK_ON_EPISODE_START: 3}
    assert stats["effects"] == {"inject_guidance": 1}
    assert stats["failures"] == {f"{HOOK_ON_EPISODE_START}:error": 1}
    assert stats["per_hook_effects"] == {"loud": 1}
    assert stats["overhead_ms"] >= 0


def test_the_notebook_is_shared_across_hooks_and_points():
    runtime = HarnessRuntime(
        _spec(
            HookEntry(
                hook_id="writer",
                hook=HOOK_ON_EPISODE_START,
                code='def hook(ctx, nb):\n    nb["note"] = "kept"\n    return None\n',
            ),
            HookEntry(
                hook_id="reader",
                hook=HOOK_ON_BEFORE_ACTION,
                code='def hook(ctx, nb):\n'
                '    return {"kind": "normalize_action", "action": "search[" + nb.get("note", "?") + "]"}\n',
            ),
        )
    )
    runtime.fire(HOOK_ON_EPISODE_START, {})
    [effect] = runtime.fire(HOOK_ON_BEFORE_ACTION, {})
    assert effect["action"] == "search[kept]"


def test_has_hooks_reports_only_installed_points():
    runtime = HarnessRuntime(_spec(HookEntry(hook_id="a", hook=HOOK_ON_EPISODE_START, code=GUIDANCE % "A")))
    assert runtime.has_hooks(HOOK_ON_EPISODE_START)
    assert not runtime.has_hooks(HOOK_ON_BEFORE_ACTION)


# -- effect normalisation ----------------------------------------------------


@pytest.mark.parametrize(
    ("hook", "result"),
    [
        (HOOK_ON_EPISODE_START, None),
        (HOOK_ON_EPISODE_START, "a string"),
        (HOOK_ON_EPISODE_START, {"kind": "inject_guidance"}),
        (HOOK_ON_EPISODE_START, {"kind": "inject_guidance", "message": "   "}),
        (HOOK_ON_EPISODE_START, {"kind": "not_a_kind", "message": "x"}),
        (HOOK_ON_EPISODE_START, {"kind": "transform_context", "observation": "x"}),
        (HOOK_ON_BEFORE_ACTION, {"kind": "normalize_action", "action": ""}),
        (HOOK_ON_BEFORE_ACTION, {"kind": "normalize_action", "action": 42}),
    ],
)
def test_unusable_returns_normalise_to_nothing(hook, result):
    assert normalise_effect(hook, result) is None


def test_effect_text_is_collapsed_and_capped():
    effect = normalise_effect(
        HOOK_ON_EPISODE_START, {"kind": "inject_guidance", "message": "  a\n\n  b  " + "x" * 2000}
    )
    assert effect is not None
    assert effect["message"].startswith("a b x")
    assert len(effect["message"]) == 900


# -- params ------------------------------------------------------------------


def test_defaults_cover_every_declared_param():
    assert set(default_params()) == set(PARAM_SPECS)
    for name, value in default_params().items():
        assert coerce_param(name, value) == value


def test_a_float_that_is_a_whole_number_is_accepted_as_an_int():
    # Editors emit JSON, and JSON has one number type.
    assert coerce_param("max_steps", 20.0) == 20
    with pytest.raises(ValueError):
        coerce_param("max_steps", 20.5)


def test_booleans_are_not_integers_here():
    with pytest.raises(ValueError):
        coerce_param("max_steps", True)


def test_a_spec_missing_a_param_is_rejected():
    with pytest.raises(ValueError, match="missing"):
        HarnessSpec(name="x", hooks=(), params={"max_steps": 10})


def test_duplicate_hook_ids_are_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        HarnessSpec(
            name="x",
            hooks=(
                HookEntry(hook_id="same", hook=HOOK_ON_EPISODE_START, code=GUIDANCE % "A"),
                HookEntry(hook_id="same", hook=HOOK_ON_EPISODE_START, code=GUIDANCE % "B"),
            ),
            params=default_params(),
        )


def test_an_unknown_hook_name_is_rejected_by_the_entry():
    with pytest.raises(ValueError, match="unknown hook"):
        HookEntry(hook_id="x", hook="on_vibes", code=GUIDANCE % "A")

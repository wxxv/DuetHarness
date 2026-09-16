"""Patch legality and the four edit actions."""

from __future__ import annotations

import pytest

from duet.harness.h0 import empty_harness, initial_harness
from duet.harness.patch import (
    ACTION_ADD_HOOK,
    ACTION_DELETE_HOOK,
    ACTION_REPLACE_HOOK,
    ACTION_SET_PARAM,
    Patch,
    PatchError,
    apply_patch,
    validate_patch,
)
from duet.harness.spec import HarnessSpec

CHECK_OPTIONS = '''
def hook(ctx, nb):
    if ctx["observation"]["page_type"] != "item_page":
        return None
    if "you have selected" in ctx["observation"]["text"].lower():
        return None
    return {
        "kind": "block_and_reprompt",
        "message": "No variant is selected yet. Choose the variant the instruction asks for first.",
    }
'''.strip()


def _patch(*actions, description: str = "") -> Patch:
    return Patch.from_dict({"description": description, "actions": list(actions)})


def test_add_hook_installs_and_records_provenance(h0):
    patch = _patch({"type": ACTION_ADD_HOOK, "hook": "on_before_commit", "code": CHECK_OPTIONS})
    updated, report = apply_patch(patch, h0)
    assert report.ok and report.hooks_added == 1
    assert len(updated.hooks_for("on_before_commit")) == 1
    assert updated.hooks[-1].origin == patch.patch_id
    assert updated.lineage == (patch.patch_id,)
    # The base is untouched: specs are values.
    assert h0.hooks_for("on_before_commit") == ()


def test_add_hook_honours_an_explicit_id(h0):
    patch = _patch(
        {"type": ACTION_ADD_HOOK, "hook": "on_before_commit", "hook_id": "commit.guard", "code": CHECK_OPTIONS}
    )
    updated, _ = apply_patch(patch, h0)
    assert "commit.guard" in updated.hook_ids()


def test_add_hook_rejects_a_duplicate_id(h0):
    patch = _patch(
        {"type": ACTION_ADD_HOOK, "hook": "on_before_commit", "hook_id": "h0.strategy", "code": CHECK_OPTIONS}
    )
    assert "already exists" in validate_patch(patch, h0).reason


def test_replace_hook_swaps_the_body_and_keeps_the_id(h0):
    new_code = 'def hook(ctx, nb):\n    return {"kind": "inject_guidance", "message": "be brief"}\n'
    patch = _patch({"type": ACTION_REPLACE_HOOK, "hook_id": "h0.strategy", "code": new_code})
    updated, report = apply_patch(patch, h0)
    assert report.hooks_replaced == 1
    entry = next(e for e in updated.hooks if e.hook_id == "h0.strategy")
    assert entry.code == new_code
    assert entry.hook == "on_episode_start"
    assert len(updated.hooks) == len(h0.hooks)


def test_delete_hook_removes_it(h0):
    patch = _patch({"type": ACTION_DELETE_HOOK, "hook_id": "h0.orient"})
    updated, report = apply_patch(patch, h0)
    assert report.hooks_deleted == 1
    assert "h0.orient" not in updated.hook_ids()


def test_set_param_clamps_to_the_declared_range(h0):
    updated, report = apply_patch(_patch({"type": ACTION_SET_PARAM, "key": "max_steps", "value": 20}), h0)
    assert report.params_set == ("max_steps",)
    assert updated.param("max_steps") == 20
    assert h0.param("max_steps") == 15


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("max_steps", 500),
        ("max_steps", 1),
        ("max_steps", "many"),
        ("max_obs_chars", 0),
        ("hook_time_budget_ms", 10_000),
        ("nonexistent", 3),
    ],
)
def test_set_param_rejects_out_of_contract_targets(h0, key, value):
    # `hook_time_budget_ms` is the load-bearing case: the harness must not be
    # able to widen its own compute budget.
    report = validate_patch(_patch({"type": ACTION_SET_PARAM, "key": key, "value": value}), h0)
    assert not report.ok


@pytest.mark.parametrize(
    ("label", "payload"),
    [
        ("not a dict", []),
        ("no actions", {"actions": []}),
        ("actions not a list", {"actions": "add_hook"}),
        ("action not a dict", {"actions": ["add_hook"]}),
        ("too many actions", {"actions": [{"type": ACTION_SET_PARAM, "key": "max_steps", "value": 9}] * 20}),
        ("wrong schema version", {"schema_version": "v0", "actions": [{"type": ACTION_SET_PARAM}]}),
    ],
)
def test_malformed_patches_are_rejected_at_parse_time(label, payload):
    with pytest.raises(PatchError):
        Patch.from_dict(payload)


def test_non_json_patch_is_rejected():
    with pytest.raises(PatchError):
        Patch.from_json("{not json")


def test_unknown_action_type_is_rejected(h0):
    assert "unknown action type" in validate_patch(_patch({"type": "rewrite_everything"}), h0).reason


def test_hook_that_does_not_compile_makes_the_patch_illegal(h0):
    patch = _patch({"type": ACTION_ADD_HOOK, "hook": "on_before_commit", "code": "import os\ndef hook(ctx, nb):\n    return None\n"})
    report = validate_patch(patch, h0)
    assert not report.ok and "action 0 (add_hook)" in report.reason
    with pytest.raises(PatchError):
        apply_patch(patch, h0)


def test_unknown_hook_name_is_rejected(h0):
    patch = _patch({"type": ACTION_ADD_HOOK, "hook": "on_vibes", "code": CHECK_OPTIONS})
    assert "unknown hook" in validate_patch(patch, h0).reason


def test_deleting_an_absent_hook_is_rejected(h0):
    assert "no installed hook" in validate_patch(_patch({"type": ACTION_DELETE_HOOK, "hook_id": "nope"}), h0).reason


def test_a_no_op_patch_is_rejected(h0):
    # Legal actions that leave the harness byte-identical still earn nothing.
    same = _patch({"type": ACTION_SET_PARAM, "key": "max_steps", "value": h0.param("max_steps")})
    assert "unchanged" in validate_patch(same, h0).reason

    identical = _patch(
        {"type": ACTION_REPLACE_HOOK, "hook_id": "h0.strategy", "code": h0.hooks[0].code}
    )
    assert "unchanged" in validate_patch(identical, h0).reason


def test_action_space_can_be_narrowed_for_the_ablation(h0):
    patch = _patch({"type": ACTION_ADD_HOOK, "hook": "on_before_commit", "code": CHECK_OPTIONS})
    assert validate_patch(patch, h0).ok
    report = validate_patch(patch, h0, allowed_actions={ACTION_SET_PARAM})
    assert not report.ok and "disabled" in report.reason


def test_actions_apply_in_order_within_one_patch(h0):
    patch = _patch(
        {"type": ACTION_ADD_HOOK, "hook": "on_before_commit", "hook_id": "tmp", "code": CHECK_OPTIONS},
        {"type": ACTION_DELETE_HOOK, "hook_id": "tmp"},
        {"type": ACTION_SET_PARAM, "key": "max_blocks", "value": 5},
    )
    updated, report = apply_patch(patch, h0)
    assert report.ok
    assert "tmp" not in updated.hook_ids()
    assert updated.param("max_blocks") == 5


def test_patch_over_the_empty_harness_reproduces_h0_hooks(h_empty):
    # The ablation depends on h0 being expressible as editor actions, so nothing
    # in it relies on a capability the editor lacks.
    actions = [
        {"type": ACTION_ADD_HOOK, "hook": entry.hook, "hook_id": entry.hook_id, "code": entry.code}
        for entry in initial_harness().hooks
    ]
    rebuilt, report = apply_patch(_patch(*actions), h_empty)
    assert report.ok
    assert rebuilt.hook_ids() == initial_harness().hook_ids()


def test_spec_round_trips_through_json(h0):
    restored = HarnessSpec.from_json(h0.to_json())
    assert restored.fingerprint() == h0.fingerprint()
    assert restored.hook_ids() == h0.hook_ids()


def test_fingerprint_tracks_behaviour_not_provenance(h0):
    patched, _ = apply_patch(_patch({"type": ACTION_SET_PARAM, "key": "max_steps", "value": 20}), h0)
    assert patched.fingerprint() != h0.fingerprint()

    reverted, _ = apply_patch(_patch({"type": ACTION_SET_PARAM, "key": "max_steps", "value": 15}), patched)
    # Two round trips leave a longer lineage and a different name, but the same
    # behaviour, so the fingerprint must agree with h0.
    assert reverted.lineage != h0.lineage
    assert reverted.name != h0.name
    assert reverted.fingerprint() == h0.fingerprint()


def test_empty_harness_is_valid_and_h0_compiles(h_empty, h0):
    from duet.harness.runtime import HarnessRuntime

    HarnessRuntime(h_empty)
    runtime = HarnessRuntime(h0)
    assert runtime.has_hooks("on_episode_start")
    assert not runtime.has_hooks("on_before_commit")

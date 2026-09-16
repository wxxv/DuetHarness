"""The editor's action space: a JSON patch over a `HarnessSpec`.

Four actions, matching the method's definition so the action-space ablation can
switch them on and off by name:

    add_hook(hook, code)                install a new hook
    replace_hook(hook_id, code[, hook]) swap the body of an installed hook
    delete_hook(hook_id)                remove an installed hook
    set_param(key, value)               retune a bounded runtime parameter

`validate_patch` is the whole legality gate for the editor: schema shape, action
whitelist, hook compilation under the sandbox, parameter ranges, and a
substantive-change check. A patch that passes here is installable; one that does
not earns reward zero and is never run.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Iterable

from duet.harness.hooks import HOOK_NAMES, coerce_param
from duet.harness.sandbox import HookCompileError, compile_hook
from duet.harness.spec import HarnessSpec, HookEntry

PATCH_SCHEMA_VERSION = "duet-patch-v1"

ACTION_ADD_HOOK = "add_hook"
ACTION_REPLACE_HOOK = "replace_hook"
ACTION_DELETE_HOOK = "delete_hook"
ACTION_SET_PARAM = "set_param"

ALL_ACTIONS: frozenset[str] = frozenset(
    {ACTION_ADD_HOOK, ACTION_REPLACE_HOOK, ACTION_DELETE_HOOK, ACTION_SET_PARAM}
)

MAX_ACTIONS = 8
MAX_DESCRIPTION_CHARS = 900
MAX_HOOK_ID_CHARS = 64


class PatchError(ValueError):
    """The patch is illegal and must score zero."""


@dataclass(frozen=True)
class Patch:
    """A validated-or-not bundle of edits, as emitted by the editor."""

    actions: tuple[dict[str, Any], ...]
    description: str = ""
    patch_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": PATCH_SCHEMA_VERSION,
            "description": self.description,
            "actions": [dict(action) for action in self.actions],
        }

    def to_json(self, *, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    def fingerprint(self) -> str:
        payload = json.dumps(
            {"actions": [dict(a) for a in self.actions]}, sort_keys=True, ensure_ascii=False
        )
        return hashlib.sha256(payload.encode()).hexdigest()[:16]

    def action_types(self) -> tuple[str, ...]:
        return tuple(str(action.get("type", "")) for action in self.actions)

    @classmethod
    def from_dict(cls, payload: dict[str, Any], *, patch_id: str = "") -> Patch:
        if not isinstance(payload, dict):
            raise PatchError("patch must be a JSON object")
        version = payload.get("schema_version")
        if version is not None and version != PATCH_SCHEMA_VERSION:
            raise PatchError(f"unsupported patch schema {version!r}, expected {PATCH_SCHEMA_VERSION!r}")
        actions = payload.get("actions")
        if not isinstance(actions, list) or not actions:
            raise PatchError("patch must carry a non-empty `actions` list")
        if len(actions) > MAX_ACTIONS:
            raise PatchError(f"patch carries {len(actions)} actions, at most {MAX_ACTIONS} allowed")
        for action in actions:
            if not isinstance(action, dict):
                raise PatchError("each action must be a JSON object")
        description = payload.get("description") or ""
        if not isinstance(description, str):
            raise PatchError("`description` must be a string")
        parsed = cls(
            actions=tuple(_canonical_keys(a) for a in actions),
            description=description.strip()[:MAX_DESCRIPTION_CHARS],
        )
        return Patch(
            actions=parsed.actions,
            description=parsed.description,
            patch_id=patch_id or f"p{parsed.fingerprint()}",
        )

    @classmethod
    def from_json(cls, text: str, *, patch_id: str = "") -> Patch:
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            raise PatchError(f"patch is not valid JSON: {exc}") from exc
        return cls.from_dict(payload, patch_id=patch_id)


#: Names an editor reaches for instead of the schema's, mapped to the schema's.
#: `hook_point` is the one that actually happens, in roughly one patch in
#: twenty, and the prompt invites it: the action grammar reads
#: `"hook": "<hook point>"`, so a model that mistakes the placeholder for the
#: key writes the placeholder. Rejecting those costs a patch that is correct in
#: every other respect and unambiguous about what it meant, so they are
#: renamed rather than refused. A key the schema already uses is never
#: overwritten.
_KEY_ALIASES = {"hook_point": "hook", "hookpoint": "hook", "hook_name": "hook"}


def _canonical_keys(action: dict[str, Any]) -> dict[str, Any]:
    canonical = dict(action)
    for alias, key in _KEY_ALIASES.items():
        if alias in canonical and not canonical.get(key):
            canonical[key] = canonical.pop(alias)
    return canonical


@dataclass
class PatchReport:
    """Why a patch was accepted or rejected, for editor diagnostics."""

    ok: bool
    reason: str = ""
    action_types: tuple[str, ...] = ()
    hooks_added: int = 0
    hooks_replaced: int = 0
    hooks_deleted: int = 0
    params_set: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "reason": self.reason,
            "action_types": list(self.action_types),
            "hooks_added": self.hooks_added,
            "hooks_replaced": self.hooks_replaced,
            "hooks_deleted": self.hooks_deleted,
            "params_set": list(self.params_set),
        }


def validate_patch(
    patch: Patch,
    base: HarnessSpec,
    *,
    allowed_actions: Iterable[str] | None = None,
) -> PatchReport:
    """Check a patch against a base harness without installing it.

    `allowed_actions` narrows the action space for the ablation; the default is
    the full set.
    """
    allowed = frozenset(allowed_actions) if allowed_actions is not None else ALL_ACTIONS
    unknown = allowed - ALL_ACTIONS
    if unknown:
        raise ValueError(f"unknown action names in allowed_actions: {sorted(unknown)}")

    report = PatchReport(ok=False, action_types=patch.action_types())
    known_ids = set(base.hook_ids())
    live_ids = set(known_ids)
    params_set: list[str] = []

    for index, action in enumerate(patch.actions):
        kind = str(action.get("type", ""))
        where = f"action {index} ({kind or 'missing type'})"
        if kind not in ALL_ACTIONS:
            report.reason = f"{where}: unknown action type"
            return report
        if kind not in allowed:
            report.reason = f"{where}: action type disabled in this configuration"
            return report

        if kind == ACTION_ADD_HOOK:
            hook = str(action.get("hook", ""))
            if hook not in HOOK_NAMES:
                report.reason = f"{where}: unknown hook {hook!r}"
                return report
            hook_id = str(action.get("hook_id") or "")
            if hook_id:
                if not _hook_id_ok(hook_id):
                    report.reason = f"{where}: malformed hook_id {hook_id!r}"
                    return report
                if hook_id in live_ids:
                    report.reason = f"{where}: hook_id {hook_id!r} already exists"
                    return report
            try:
                compile_hook(str(action.get("code", "")))
            except HookCompileError as exc:
                report.reason = f"{where}: {exc}"
                return report
            live_ids.add(hook_id or f"{hook}:pending{index}")
            report.hooks_added += 1

        elif kind == ACTION_REPLACE_HOOK:
            hook_id = str(action.get("hook_id", ""))
            if hook_id not in live_ids:
                report.reason = f"{where}: no installed hook with id {hook_id!r}"
                return report
            hook = str(action.get("hook") or _hook_kind(base, hook_id))
            if hook not in HOOK_NAMES:
                report.reason = f"{where}: unknown hook {hook!r}"
                return report
            try:
                compile_hook(str(action.get("code", "")))
            except HookCompileError as exc:
                report.reason = f"{where}: {exc}"
                return report
            report.hooks_replaced += 1

        elif kind == ACTION_DELETE_HOOK:
            hook_id = str(action.get("hook_id", ""))
            if hook_id not in live_ids:
                report.reason = f"{where}: no installed hook with id {hook_id!r}"
                return report
            live_ids.discard(hook_id)
            report.hooks_deleted += 1

        else:  # ACTION_SET_PARAM
            key = str(action.get("key", ""))
            try:
                coerce_param(key, action.get("value"), benchmark=base.benchmark)
            except ValueError as exc:
                report.reason = f"{where}: {exc}"
                return report
            params_set.append(key)

    report.params_set = tuple(params_set)
    if not (report.hooks_added or report.hooks_replaced or report.hooks_deleted or params_set):
        report.reason = "patch carries no effective edit"
        return report

    # A patch whose result is byte-identical to the base is a no-op even though
    # every individual action was legal -- for instance setting a parameter to
    # the value it already had, or replacing a hook with its own body.
    try:
        candidate = _apply(patch, base)
    except PatchError as exc:
        report.reason = str(exc)
        return report
    if candidate.fingerprint() == base.fingerprint():
        report.reason = "patch leaves the harness unchanged"
        return report

    report.ok = True
    return report


def apply_patch(
    patch: Patch,
    base: HarnessSpec,
    *,
    allowed_actions: Iterable[str] | None = None,
) -> tuple[HarnessSpec, PatchReport]:
    """Validate then install, returning the new harness.

    Raises PatchError when the patch is illegal, so callers cannot accidentally
    install something that only half-validated.
    """
    report = validate_patch(patch, base, allowed_actions=allowed_actions)
    if not report.ok:
        raise PatchError(report.reason)
    return _apply(patch, base), report


def _apply(patch: Patch, base: HarnessSpec) -> HarnessSpec:
    hooks = list(base.hooks)
    params = dict(base.params)

    for index, action in enumerate(patch.actions):
        kind = str(action.get("type", ""))
        if kind == ACTION_ADD_HOOK:
            hook = str(action["hook"])
            hook_id = str(action.get("hook_id") or "").strip()
            if not hook_id:
                hook_id = _mint_hook_id(hook, patch.patch_id, index, {e.hook_id for e in hooks})
            hooks.append(
                HookEntry(hook_id=hook_id, hook=hook, code=str(action["code"]), origin=patch.patch_id)
            )
        elif kind == ACTION_REPLACE_HOOK:
            hook_id = str(action["hook_id"])
            position = _index_of(hooks, hook_id)
            hook = str(action.get("hook") or hooks[position].hook)
            hooks[position] = HookEntry(
                hook_id=hook_id, hook=hook, code=str(action["code"]), origin=patch.patch_id
            )
        elif kind == ACTION_DELETE_HOOK:
            del hooks[_index_of(hooks, str(action["hook_id"]))]
        else:
            key = str(action["key"])
            params[key] = coerce_param(key, action.get("value"), benchmark=base.benchmark)

    # `benchmark` is carried over explicitly: this builds a fresh spec rather than
    # replacing fields on the base, so a field left out here would be silently
    # reset to the default on the first patch of every ALFWorld run.
    return HarnessSpec(
        hooks=tuple(hooks),
        params=params,
        lineage=(*base.lineage, patch.patch_id),
        name=patch.patch_id or base.name,
        benchmark=base.benchmark,
    )


def _index_of(hooks: list[HookEntry], hook_id: str) -> int:
    for position, entry in enumerate(hooks):
        if entry.hook_id == hook_id:
            return position
    raise PatchError(f"no installed hook with id {hook_id!r}")


def _hook_kind(base: HarnessSpec, hook_id: str) -> str:
    for entry in base.hooks:
        if entry.hook_id == hook_id:
            return entry.hook
    return ""


def _hook_id_ok(hook_id: str) -> bool:
    return (
        0 < len(hook_id) <= MAX_HOOK_ID_CHARS
        and not hook_id.startswith("_")
        and all(ch.isalnum() or ch in "-_." for ch in hook_id)
    )


def _mint_hook_id(hook: str, patch_id: str, index: int, taken: set[str]) -> str:
    stem = f"{hook}.{patch_id or 'p'}.{index}"
    candidate = stem
    suffix = 1
    while candidate in taken:
        candidate = f"{stem}.{suffix}"
        suffix += 1
    return candidate

"""The serialised harness: an ordered hook list plus tunable parameters.

A `HarnessSpec` is a value, not a live object. It is what gets written into a
checkpoint, kept in the harness history pool, diffed between rounds, and handed
to the editor as the object under edit. Compiling it into something executable is
`HarnessRuntime`'s job.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field, replace
from typing import Any, Iterable

from duet.harness.hooks import (
    DEFAULT_BENCHMARK,
    HOOK_NAMES,
    coerce_param,
    default_params,
    param_specs,
)

SCHEMA_VERSION = "duet-harness-v1"


@dataclass(frozen=True)
class HookEntry:
    """One installed hook.

    `hook_id` is the handle `replace_hook` and `delete_hook` address, so it has
    to be stable across rounds; `origin` records which patch introduced the
    entry, which is what makes harness lineage auditable.
    """

    hook_id: str
    hook: str
    code: str
    origin: str = "h0"

    def __post_init__(self) -> None:
        if not self.hook_id or not isinstance(self.hook_id, str):
            raise ValueError("hook_id must be a non-empty string")
        if self.hook not in HOOK_NAMES:
            raise ValueError(f"unknown hook {self.hook!r}; allowed: {HOOK_NAMES}")
        if not isinstance(self.code, str) or not self.code.strip():
            raise ValueError(f"hook {self.hook_id!r} has empty code")

    def to_dict(self) -> dict[str, Any]:
        return {"hook_id": self.hook_id, "hook": self.hook, "code": self.code, "origin": self.origin}

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> HookEntry:
        return cls(
            hook_id=str(payload["hook_id"]),
            hook=str(payload["hook"]),
            code=str(payload["code"]),
            origin=str(payload.get("origin", "unknown")),
        )


@dataclass(frozen=True)
class HarnessSpec:
    """A complete harness. Immutable; `apply_patch` returns a new one."""

    hooks: tuple[HookEntry, ...] = ()
    params: dict[str, Any] = field(default_factory=default_params)
    #: Patch ids applied to reach this harness, oldest first.
    lineage: tuple[str, ...] = ()
    name: str = "h0"
    #: Which benchmark's parameter bounds this harness is validated against.
    #: `max_steps: 50` is legal for ALFWorld and out of range for WebShop, so a
    #: harness file that does not say which one it belongs to is under-specified.
    benchmark: str = DEFAULT_BENCHMARK

    def __post_init__(self) -> None:
        seen: set[str] = set()
        for entry in self.hooks:
            if entry.hook_id in seen:
                raise ValueError(f"duplicate hook_id {entry.hook_id!r}")
            seen.add(entry.hook_id)
        missing = set(param_specs(self.benchmark)) - set(self.params)
        if missing:
            raise ValueError(f"harness params missing {sorted(missing)}")
        for key, value in self.params.items():
            coerce_param(key, value, benchmark=self.benchmark)

    # -- queries -------------------------------------------------------------

    def hooks_for(self, hook: str) -> tuple[HookEntry, ...]:
        """Installed hooks at one lifecycle point, in installation order."""
        return tuple(entry for entry in self.hooks if entry.hook == hook)

    def hook_ids(self) -> tuple[str, ...]:
        return tuple(entry.hook_id for entry in self.hooks)

    def param(self, name: str) -> Any:
        return self.params[name]

    def fingerprint(self) -> str:
        """Behavioural hash: which hooks run, with what bodies, under what params.

        Deliberately excludes `name`, `lineage` and each entry's `origin`. Those
        are provenance, and two harnesses that behave identically must hash the
        same or the no-op patch check cannot work -- every patch renames the
        harness after itself, which would otherwise make every patch look like a
        change.

        `benchmark` is excluded as well, for a blunter reason: this hash is shown
        to the editor, so folding a new field into it would rewrite every WebShop
        editor prompt and with it the Phase-E run the main experiment reports.
        Nothing is lost -- fingerprints are only ever compared within one run,
        which is within one benchmark.
        """
        payload = json.dumps(
            {
                "hooks": [
                    {"hook_id": entry.hook_id, "hook": entry.hook, "code": entry.code}
                    for entry in self.hooks
                ],
                "params": dict(sorted(self.params.items())),
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode()).hexdigest()[:16]

    # -- construction --------------------------------------------------------

    def with_hooks(self, hooks: Iterable[HookEntry]) -> HarnessSpec:
        return replace(self, hooks=tuple(hooks))

    def with_params(self, params: dict[str, Any]) -> HarnessSpec:
        return replace(self, params=dict(params))

    # -- serialisation -------------------------------------------------------

    def to_dict(self, *, include_lineage: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "name": self.name,
            "benchmark": self.benchmark,
            "hooks": [entry.to_dict() for entry in self.hooks],
            "params": dict(sorted(self.params.items())),
        }
        if include_lineage:
            payload["lineage"] = list(self.lineage)
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> HarnessSpec:
        version = payload.get("schema_version")
        if version != SCHEMA_VERSION:
            raise ValueError(f"unsupported harness schema {version!r}, expected {SCHEMA_VERSION!r}")
        # Harness files written before benchmarks were selectable are WebShop's.
        benchmark = str(payload.get("benchmark") or DEFAULT_BENCHMARK)
        params = default_params(benchmark)
        params.update(payload.get("params") or {})
        return cls(
            hooks=tuple(HookEntry.from_dict(item) for item in payload.get("hooks") or []),
            params=params,
            lineage=tuple(payload.get("lineage") or []),
            name=str(payload.get("name", "unnamed")),
            benchmark=benchmark,
        )

    def to_json(self, *, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    @classmethod
    def from_json(cls, text: str) -> HarnessSpec:
        return cls.from_dict(json.loads(text))

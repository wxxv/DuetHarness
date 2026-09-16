"""Compile a `HarnessSpec` into something an episode can fire.

One runtime instance serves one episode: it owns the per-episode scratch dict
(`nb`) that hooks share, and it accumulates the firing counts and overhead that
later become part of the evidence packet. Compilation happens once per runtime,
up front, so a spec that cannot compile fails loudly at episode setup rather
than silently mid-episode.

Hook ordering is installation order within a lifecycle point. When several hooks
at the same point return effects, the *last* action-affecting effect wins and any
`block_and_reprompt` short-circuits the rest, because blocking means the action
never happens and later opinions about it are moot.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from duet.harness.hooks import HOOK_NAMES
from duet.harness.sandbox import HookExecution, HookFn, compile_hook, run_hook
from duet.harness.spec import HarnessSpec


@dataclass
class HookStats:
    """What the harness cost and how often it intervened."""

    fired: Counter[str] = field(default_factory=Counter)
    effects: Counter[str] = field(default_factory=Counter)
    failures: Counter[str] = field(default_factory=Counter)
    overhead_ms: float = 0.0
    #: hook_id -> times that specific hook produced an effect, for
    #: delete/replace analysis across rounds.
    per_hook_effects: Counter[str] = field(default_factory=Counter)

    def to_dict(self) -> dict[str, Any]:
        return {
            "fired": dict(self.fired),
            "effects": dict(self.effects),
            "failures": dict(self.failures),
            "overhead_ms": round(self.overhead_ms, 2),
            "per_hook_effects": dict(self.per_hook_effects),
        }


class HarnessRuntime:
    """A compiled harness bound to one episode."""

    def __init__(self, spec: HarnessSpec) -> None:
        self.spec = spec
        self.params = dict(spec.params)
        self.stats = HookStats()
        #: Shared, mutable scratch space passed to every hook by reference. This
        #: is the harness's memory; there is no separate memory effect.
        self.notebook: dict[str, Any] = {}
        self._compiled: dict[str, list[tuple[str, HookFn]]] = {name: [] for name in HOOK_NAMES}
        for entry in spec.hooks:
            self._compiled[entry.hook].append((entry.hook_id, compile_hook(entry.code)))

    def has_hooks(self, hook: str) -> bool:
        return bool(self._compiled.get(hook))

    def fire(self, hook: str, ctx: dict[str, Any]) -> list[dict[str, Any]]:
        """Run every hook installed at one lifecycle point.

        Returns the effects that survived normalisation, in firing order. A
        `block_and_reprompt` truncates the list: the action is not going to
        happen, so later effects on it are meaningless.
        """
        effects: list[dict[str, Any]] = []
        for hook_id, fn in self._compiled.get(hook, ()):
            execution: HookExecution = run_hook(fn, hook, ctx, self.notebook)
            self.stats.fired[hook] += 1
            self.stats.overhead_ms += execution.elapsed_ms
            if execution.failure:
                self.stats.failures[f"{hook}:{execution.failure}"] += 1
                continue
            if execution.effect is None:
                continue
            effects.append({**execution.effect, "hook_id": hook_id})
            self.stats.effects[execution.effect["kind"]] += 1
            self.stats.per_hook_effects[hook_id] += 1
            if execution.effect["kind"] == "block_and_reprompt":
                break
        return effects

"""The evidence packet $s_i$: what the editor is allowed to learn from a batch.

Everything here is assembled by explicit whitelist. That is not stylistic
caution: a `Trajectory` carries `reward`, `success` and `verifier_info` on the
same object as the runtime signals, so a blacklist would leak the moment someone
adds a field and forgets this file. Nothing is copied that was not named.

The boundary is stricter than Harness-R1's, which labels each trace it shows with
that trace's final reward. Section 3.2 of the method rules that out: baseline
reward is verifier-derived and stays in the isolated scorer. So the packet does
not merely omit reward from its text -- it never consults reward at all, not even
to *choose* which trajectories to show, because a packet built from "the failures"
tells the editor which episodes failed just as surely as printing the number
would.

What replaces it is the set of signals the policy itself could see: an action the
store ignored, an action repeated, a page that did not change, a step budget
spent, an episode that ended without submitting anything. Those identify a
troubled episode without anyone consulting the verifier. The cost is real and
worth naming: an episode that confidently bought the wrong product looks healthy
from inside, so the packet cannot single it out. The editor has to find that class
of failure through the aggregate outcome its patches produce, which is exactly
what $\\Delta_B$ measures.

Product ids are replaced by stable per-packet aliases -- the first distinct id
becomes `[PRODUCT_1]`, the second `[PRODUCT_2]`. Aliasing rather than blanking
keeps the one thing about ids that matters to a harness, which is whether the
policy kept revisiting the same product, while leaving nothing to hard-code.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

from duet.phase_e.editor_profile import EditorProfile, editor_profile
from duet.rollout.trajectory import TERMINAL_END_REASONS, Trajectory

#: A WebShop product id, in either case: observations spell them upper-case and
#: clickables lower-case, and both reach the packet.
ASIN_RE = re.compile(r"\bB0[A-Z0-9]{8}\b", re.IGNORECASE)

DEFAULT_MAX_TRACES = 8
DEFAULT_MAX_OBS_CHARS = 900
DEFAULT_MAX_STEPS_PER_TRACE = 12
DEFAULT_MAX_TOKENS = 6000

#: Every WebShop page repeats the instruction verbatim as its own preamble. The
#: trace already states it once, so stripping it is pure savings.
_INSTRUCTION_PREAMBLE = re.compile(
    r"^\s*(?:WebShop\s*\[SEP\]\s*)?Instruction:\s*\[SEP\].*?\[SEP\]\s*", re.DOTALL
)

#: Rough characters per token, for budgeting only. Under-counting would truncate
#: the packet on the editor's side instead of ours, which is worse.
CHARS_PER_TOKEN = 3.5


class Aliaser:
    """Stable `[PRODUCT_n]` names, shared across a whole packet."""

    def __init__(self) -> None:
        self._seen: dict[str, str] = {}

    def scrub(self, text: str) -> str:
        def replace(match: re.Match[str]) -> str:
            key = match.group(0).upper()
            if key not in self._seen:
                self._seen[key] = f"[PRODUCT_{len(self._seen) + 1}]"
            return self._seen[key]

        return ASIN_RE.sub(replace, text or "")

    @property
    def distinct(self) -> int:
        return len(self._seen)


@dataclass(frozen=True)
class TraceStep:
    """One turn, as the policy experienced it."""

    turn: int
    response: str
    action: str | None
    recognised: bool
    blocked: bool
    block_message: str | None
    page_type: str
    observation: str

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "turn": self.turn,
            "action": self.action,
            "recognised": self.recognised,
            "page_type": self.page_type,
            "observation": self.observation,
        }
        if self.blocked:
            payload["blocked_by_harness"] = True
            payload["block_message"] = self.block_message
        if self.action is None:
            payload["response"] = self.response
        return payload


@dataclass(frozen=True)
class TraceExcerpt:
    """One episode, compressed. No task identity, no reward, no verifier fields."""

    instruction: str
    end_reason: str
    turns: int
    env_steps: int
    signals: dict[str, Any]
    steps: tuple[TraceStep, ...]
    omitted_steps: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "instruction": self.instruction,
            "end_reason": self.end_reason,
            "turns": self.turns,
            "env_steps": self.env_steps,
            "signals": dict(self.signals),
            "omitted_steps": self.omitted_steps,
            "steps": [step.to_dict() for step in self.steps],
        }


@dataclass(frozen=True)
class EvidencePacket:
    """$s_i$ for one batch under one harness."""

    harness_name: str
    harness_fingerprint: str
    episodes: int
    scope: dict[str, Any]
    signals: dict[str, Any]
    harness_activity: dict[str, Any]
    traces: tuple[TraceExcerpt, ...] = ()
    distinct_products: int = 0
    batch_index: int | None = None
    #: Which environment these episodes came from, so `render_markdown` words the
    #: environment-specific lines correctly. Defaults to WebShop, matching every
    #: packet recorded before ALFWorld existed.
    benchmark: str = "webshop"

    def to_dict(self) -> dict[str, Any]:
        return {
            "harness": {"name": self.harness_name, "fingerprint": self.harness_fingerprint},
            "batch_index": self.batch_index,
            "episodes": self.episodes,
            "scope": dict(self.scope),
            "signals": dict(self.signals),
            "harness_activity": dict(self.harness_activity),
            "distinct_products": self.distinct_products,
            "traces": [trace.to_dict() for trace in self.traces],
        }

    def render_markdown(self) -> str:
        return render_packet(self)


def _trouble_score(signals: dict[str, Any], progress_flags: Sequence[str] = ()) -> int:
    """How much a trajectory has to teach, using only policy-visible signals.

    An episode that never made progress is weighted hardest: it spent a whole
    budget without ever being in a position to finish, which is the failure mode a
    harness has the most leverage over. What counts as progress is the benchmark's
    to say -- opening a product page on WebShop, picking anything up on ALFWorld --
    so the flags come from its adapter. WebShop declares exactly one, which is how
    this keeps ranking its episodes as it did.
    """
    score = 0
    score += 2 * int(signals["unrecognised_actions"])
    score += int(signals["repeated_actions"])
    score += int(signals["blocked_actions"])
    if not all(signals[flag] for flag in progress_flags):
        score += 4
    if signals["end_reason"] not in TERMINAL_END_REASONS:
        score += 3
    return score


def select_trajectories(
    trajectories: Sequence[Trajectory], *, limit: int
) -> list[Trajectory]:
    """Pick up to `limit` episodes, round-robin across how they ended.

    Round-robin rather than worst-first so one dominant failure mode cannot fill
    the packet: the editor needs to see that episodes end several different ways,
    or it will patch for the one it was shown.
    """
    flags = trajectories[0].adapter().signal_flags if trajectories else ()

    buckets: dict[str, list[Trajectory]] = defaultdict(list)
    for trajectory in trajectories:
        buckets[trajectory.end_reason].append(trajectory)
    for bucket in buckets.values():
        bucket.sort(key=lambda t: -_trouble_score(t.runtime_signals(), flags))

    # Deterministic bucket order, most troubled bucket first.
    order = sorted(
        buckets,
        key=lambda reason: (
            -max(_trouble_score(t.runtime_signals(), flags) for t in buckets[reason]),
            reason,
        ),
    )
    chosen: list[Trajectory] = []
    position = 0
    while len(chosen) < limit:
        added = False
        for reason in order:
            bucket = buckets[reason]
            if position < len(bucket):
                chosen.append(bucket[position])
                added = True
                if len(chosen) >= limit:
                    break
        if not added:
            break
        position += 1
    return chosen


def _excerpt(
    trajectory: Trajectory,
    aliaser: Aliaser,
    *,
    max_steps: int,
    max_obs_chars: int,
) -> TraceExcerpt:
    turns = trajectory.turns
    omitted = 0
    if len(turns) > max_steps:
        # Keep the opening and the ending: the first turns show how the episode
        # was set up, the last show how it went wrong.
        head = max(2, max_steps // 3)
        tail = max_steps - head
        omitted = len(turns) - max_steps
        turns = [*turns[:head], *turns[-tail:]]

    steps = tuple(
        TraceStep(
            turn=turn.index,
            response=aliaser.scrub(turn.raw_response)[:200],
            action=aliaser.scrub(turn.action) if turn.action else None,
            recognised=turn.action_recognised,
            blocked=turn.blocked,
            block_message=aliaser.scrub(turn.block_message) if turn.block_message else None,
            page_type=turn.page_type,
            observation=_observation(
                turn.page_type,
                turn.observation,
                max_obs_chars,
                aliaser,
                editor_profile(trajectory.benchmark),
            ),
        )
        for turn in turns
    )
    signals = trajectory.runtime_signals()
    return TraceExcerpt(
        instruction=aliaser.scrub(trajectory.instruction_text),
        end_reason=trajectory.end_reason,
        turns=trajectory.num_turns,
        env_steps=trajectory.env_steps,
        signals=_trace_signals(signals, trajectory.adapter()),
        steps=steps,
        omitted_steps=omitted,
    )


def _trace_signals(signals: dict[str, Any], adapter: Any) -> dict[str, Any]:
    """The per-episode signal line, in the order it reaches the editor.

    Rendered with `repr` into the prompt, so the order is part of the prompt and
    not a formatting detail. The arrangement is the benchmark's counts, then the
    three that mean the same thing everywhere, then its progress flags, then
    whatever else it reports -- which for WebShop is exactly the order the editor
    was shown throughout that experiment.
    """
    accounted = set(adapter.signal_counters) | set(adapter.signal_flags)
    extra = [key for key in adapter.trajectory_signals(()) if key not in accounted]
    keys = [
        *adapter.signal_counters,
        "unrecognised_actions",
        "blocked_actions",
        "repeated_actions",
        *adapter.signal_flags,
        *extra,
    ]
    return {key: signals[key] for key in keys}


def _observation(
    page_type: str, text: str, limit: int, aliaser: Aliaser, profile: EditorProfile
) -> str:
    """One observation, budgeted by how much a harness decision depends on it.

    Where the profile names an `essential_marker`, the part after it is paid for
    first and the head gets what is left, because the two halves fail differently
    when cut -- see `EditorProfile.essential_marker`. Where it does not, this is a
    plain head truncation.

    Aliasing runs *after* truncation rather than before, so a results page the
    packet only shows the head of does not mint aliases for the forty products it
    dropped -- which is what turned a single batch into ninety-seven `[PRODUCT_n]`
    names and made the numbering useless for spotting a revisit.
    """
    share = profile.observation_shares.get(page_type, profile.default_observation_share)
    budget = int(limit * share)
    if budget <= 0 or not text:
        return ""
    body = _INSTRUCTION_PREAMBLE.sub("", text)
    if len(body) <= budget:
        return aliaser.scrub(body)

    head, marker, tail = (
        body.partition(profile.essential_marker)
        if profile.essential_marker
        else (body, "", "")
    )
    essential = marker + tail
    if len(essential) >= budget:
        # The part that had to survive does not fit either, so there is nothing
        # left to protect: keep its end, where the last commands are at least
        # spelled in full.
        kept = body[-budget:]
        return aliaser.scrub(f"{_dropped(len(body) - budget)} {kept}")
    room = budget - len(essential)
    return aliaser.scrub(f"{head[:room]} {_dropped(len(head) - room)}{essential}")


def _dropped(count: int) -> str:
    return f"...[{count} more characters]"


def _aggregate_signals(trajectories: Sequence[Trajectory]) -> dict[str, Any]:
    rows = [t.runtime_signals() for t in trajectories]
    n = len(rows) or 1
    # Which of the benchmark's signals to average and which to take the rate of.
    # Read off the adapter rather than listed here, so the aggregate follows the
    # benchmark instead of raising a KeyError on a signal WebShop happens not to
    # have. The insertion order below reproduces the WebShop packets the editor
    # was trained against.
    adapter = trajectories[0].adapter() if trajectories else None
    counters = adapter.signal_counters if adapter else ()
    flags = adapter.signal_flags if adapter else ()

    def rate(key: str) -> float:
        return round(sum(1 for row in rows if row[key]) / n, 3)

    def per_episode(key: str) -> float:
        return round(sum(row[key] for row in rows) / n, 2)

    return {
        "turns_mean": round(sum(row["turns"] for row in rows) / n, 2),
        "env_steps_mean": per_episode("env_steps"),
        **{f"{key}_mean": per_episode(key) for key in counters},
        "unrecognised_actions_mean": per_episode("unrecognised_actions"),
        "blocked_actions_mean": per_episode("blocked_actions"),
        "repeated_actions_mean": per_episode("repeated_actions"),
        **{f"{key}_rate": rate(key) for key in flags},
        "episodes_with_unrecognised_actions": sum(
            1 for row in rows if row["unrecognised_actions"]
        ),
        "episodes_with_repeated_actions": sum(1 for row in rows if row["repeated_actions"]),
    }


def _harness_activity(trajectories: Sequence[Trajectory]) -> dict[str, Any]:
    """Which installed hooks actually fired, which is what `delete_hook` needs."""
    fired: Counter[str] = Counter()
    effects: Counter[str] = Counter()
    failures: Counter[str] = Counter()
    overhead = 0.0
    for trajectory in trajectories:
        stats = trajectory.hook_stats or {}
        fired.update(stats.get("fired") or {})
        effects.update(stats.get("effects") or {})
        failures.update(stats.get("failures") or {})
        overhead += float(stats.get("overhead_ms") or 0.0)
    n = len(trajectories) or 1
    return {
        "fired": dict(fired.most_common()),
        "effects": dict(effects.most_common()),
        "failures": dict(failures.most_common()),
        "overhead_ms_per_episode": round(overhead / n, 3),
    }


def build_packet(
    trajectories: Sequence[Trajectory],
    *,
    max_traces: int = DEFAULT_MAX_TRACES,
    max_obs_chars: int = DEFAULT_MAX_OBS_CHARS,
    max_steps_per_trace: int = DEFAULT_MAX_STEPS_PER_TRACE,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    batch_index: int | None = None,
) -> EvidencePacket:
    """Compress one batch of rollouts into the packet the editor reads."""
    if not trajectories:
        raise ValueError("cannot build a packet from an empty batch")

    aliaser = Aliaser()
    scope = {
        "episodes": len(trajectories),
        "end_reasons": dict(Counter(t.end_reason for t in trajectories).most_common()),
        "submitted_rate": round(
            sum(1 for t in trajectories if t.end_reason in TERMINAL_END_REASONS) / len(trajectories),
            3,
        ),
    }

    traces: list[TraceExcerpt] = []
    budget_chars = int(max_tokens * CHARS_PER_TOKEN)
    used = 0
    for trajectory in select_trajectories(trajectories, limit=max_traces):
        excerpt = _excerpt(
            trajectory, aliaser, max_steps=max_steps_per_trace, max_obs_chars=max_obs_chars
        )
        cost = sum(len(step.observation) + len(step.action or "") for step in excerpt.steps)
        cost += len(excerpt.instruction) + 200
        if traces and used + cost > budget_chars:
            break
        traces.append(excerpt)
        used += cost

    return EvidencePacket(
        harness_name=trajectories[0].harness_name,
        harness_fingerprint=trajectories[0].harness_fingerprint,
        episodes=len(trajectories),
        scope=scope,
        signals=_aggregate_signals(trajectories),
        harness_activity=_harness_activity(trajectories),
        traces=tuple(traces),
        distinct_products=aliaser.distinct,
        batch_index=batch_index,
        benchmark=trajectories[0].benchmark,
    )


def render_packet(packet: EvidencePacket) -> str:
    """The packet as the editor reads it."""
    lines = [
        f"## Batch evidence: {packet.episodes} episodes under harness "
        f"`{packet.harness_name}` ({packet.harness_fingerprint})",
        "",
        "### How the episodes ended",
        "",
    ]
    for reason, count in packet.scope["end_reasons"].items():
        lines.append(f"- `{reason}`: {count} of {packet.episodes}")
    profile = editor_profile(packet.benchmark)
    if profile.submitted_line:
        lines.append(
            f"- {profile.submitted_line}: {packet.scope['submitted_rate']:.0%} of episodes"
        )
    lines += ["", "### Runtime signals, averaged over the batch", ""]
    for key, value in packet.signals.items():
        lines.append(f"- {key.replace('_', ' ')}: {value}")

    activity = packet.harness_activity
    lines += ["", "### What the installed hooks did", ""]
    if activity["fired"]:
        for hook_id, count in activity["fired"].items():
            effects = activity["effects"].get(hook_id, 0)
            failures = activity["failures"].get(hook_id, 0)
            lines.append(
                f"- `{hook_id}`: fired {count} times, produced {effects} effects"
                + (f", failed {failures} times" if failures else "")
            )
    else:
        lines.append("- no hook fired in this batch")
    lines.append(f"- harness overhead: {activity['overhead_ms_per_episode']} ms per episode")

    lines += ["", f"### {len(packet.traces)} representative episodes", ""]
    for index, trace in enumerate(packet.traces, start=1):
        lines += [
            f"#### Episode {index} — ended `{trace.end_reason}` after {trace.turns} turns "
            f"({trace.env_steps} environment steps)",
            "",
            f"Instruction: {trace.instruction}",
            "",
            f"Signals: {trace.signals}",
            "",
        ]
        for step in trace.steps:
            if step.action is None:
                lines.append(f"- turn {step.turn}: no parseable action in `{step.response}`")
            else:
                mark = "" if step.recognised else f"  <- {profile.ignored_action_note}"
                lines.append(f"- turn {step.turn}: `{step.action}`{mark}")
            if step.blocked:
                lines.append(f"    - harness blocked it: {step.block_message}")
            if step.observation:
                lines.append(f"    - {step.page_type}: {step.observation}")
        if trace.omitted_steps:
            lines.append(f"- ({trace.omitted_steps} middle turns omitted)")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


#: Keys that must never appear anywhere in a rendered or serialised packet.
FORBIDDEN_PACKET_KEYS = frozenset(
    {
        "reward",
        "success",
        "verifier_info",
        "r_type",
        "r_att",
        "r_option",
        "r_price",
        "goal_index",
        "asin",
        "price_upper",
        "attributes",
        "goal_options",
    }
)


def assert_packet_boundary(payload: Any, *, path: str = "packet") -> None:
    """Raise if a serialised packet carries a verifier-derived field."""
    if isinstance(payload, dict):
        for key, value in payload.items():
            if isinstance(key, str) and key.lower() in FORBIDDEN_PACKET_KEYS:
                raise AssertionError(f"{path}.{key} crosses the information boundary")
            assert_packet_boundary(value, path=f"{path}.{key}")
    elif isinstance(payload, (list, tuple)):
        for index, value in enumerate(payload):
            assert_packet_boundary(value, path=f"{path}[{index}]")


def aggregate_packets(
    packets: Iterable[EvidencePacket], *, max_traces: int = DEFAULT_MAX_TRACES
) -> EvidencePacket:
    """$\\bar s_t$: one packet summarising a round, for the persistent harness.

    Algorithm 1 step 15 builds the round's persistent patch from this rather than
    from any single batch. The field structure is identical to a single-batch
    packet so the editor sees one format; only the counts are pooled and the
    traces are drawn round-robin across the batches.
    """
    packets = list(packets)
    if not packets:
        raise ValueError("cannot aggregate an empty set of packets")

    episodes = sum(packet.episodes for packet in packets)
    end_reasons: Counter[str] = Counter()
    for packet in packets:
        end_reasons.update(packet.scope["end_reasons"])

    def pooled(section: str, key: str) -> float:
        total = sum(
            getattr(packet, section)[key] * packet.episodes
            for packet in packets
            if key in getattr(packet, section)
        )
        return round(total / episodes, 3)

    signals = {key: pooled("signals", key) for key in packets[0].signals}
    fired: Counter[str] = Counter()
    effects: Counter[str] = Counter()
    failures: Counter[str] = Counter()
    overhead = 0.0
    for packet in packets:
        fired.update(packet.harness_activity["fired"])
        effects.update(packet.harness_activity["effects"])
        failures.update(packet.harness_activity["failures"])
        overhead += packet.harness_activity["overhead_ms_per_episode"] * packet.episodes

    traces: list[TraceExcerpt] = []
    position = 0
    while len(traces) < max_traces:
        added = False
        for packet in packets:
            if position < len(packet.traces):
                traces.append(packet.traces[position])
                added = True
                if len(traces) >= max_traces:
                    break
        if not added:
            break
        position += 1

    return EvidencePacket(
        harness_name=packets[0].harness_name,
        harness_fingerprint=packets[0].harness_fingerprint,
        episodes=episodes,
        scope={
            "episodes": episodes,
            "batches": len(packets),
            "end_reasons": dict(end_reasons.most_common()),
            "submitted_rate": round(
                sum(packet.scope["submitted_rate"] * packet.episodes for packet in packets)
                / episodes,
                3,
            ),
        },
        signals=signals,
        harness_activity={
            "fired": dict(fired.most_common()),
            "effects": dict(effects.most_common()),
            "failures": dict(failures.most_common()),
            "overhead_ms_per_episode": round(overhead / episodes, 3),
        },
        traces=tuple(traces),
        distinct_products=sum(packet.distinct_products for packet in packets),
    )


__all__ = [
    "ASIN_RE",
    "Aliaser",
    "EvidencePacket",
    "FORBIDDEN_PACKET_KEYS",
    "TraceExcerpt",
    "TraceStep",
    "aggregate_packets",
    "assert_packet_boundary",
    "build_packet",
    "render_packet",
    "select_trajectories",
]

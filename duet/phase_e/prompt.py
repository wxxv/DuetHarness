"""The editor's prompt, generated from the definitions it has to obey.

Every constraint stated here is read out of `hooks.py`, `sandbox.py` and
`patch.py` at call time rather than written down twice. That is the whole point
of the module: a prompt that lists the hook points by hand goes stale the first
time someone adds one, and the failure is silent -- the editor keeps emitting
patches against a schema that no longer exists and the rejection rate climbs for
reasons nobody can see in the reward.

The response protocol is Harness-R1's `prefill_think_patch`: the chat template
opens the assistant's thinking block, and the reply continues it rather than
opening its own.

    ...reasoning...</think>
    <patch> {"description": "...", "actions": [...]} </patch>

That asymmetry is the whole point of the protocol and the easiest thing to get
wrong. A reply that opens with its own `<think>` nests inside the one the
template already opened, and a demonstration written that way trains the model
to do it -- which is train/sample drift that raises no error and shows up only
as a fallen format-validity rate.

The skeleton shown to the model keeps a placeholder where the reasoning goes,
and states the shape of that reasoning separately. Filling the skeleton in with
the reasoning's actual structure is a trap worth naming, because it looks like
a clarification: a template whose thinking half is a literal four-item list
comes back as a four-item list and nothing else, `</think>` included, since
reaching item four reads as reaching the end of the answer. The teacher then
writes demonstrations with no closing tag at all, and every one of them teaches
the editor to run its reasoning and its patch together.
"""

from __future__ import annotations

from typing import Iterable

from duet.harness.hooks import (
    DEFAULT_BENCHMARK,
    EFFECT_KINDS,
    HARD_MAX_BLOCKS,
    MAX_EFFECT_TEXT_CHARS,
    hard_max_steps,
    param_specs,
)
from duet.harness.patch import ALL_ACTIONS, MAX_ACTIONS
from duet.harness.sandbox import (
    DEFAULT_TIME_BUDGET_S,
    FORBIDDEN_NODES,
    MAX_HELPERS,
    MAX_SOURCE_CHARS,
    SAFE_BUILTIN_NAMES,
    SAFE_MODULES,
)
from duet.harness.spec import HarnessSpec
from duet.phase_e.editor_profile import EditorProfile, editor_profile
from duet.phase_e.packet import EvidencePacket

#: The length to aim for, as opposed to the length that gets you rejected. The
#: sandbox ceiling is per hook, so a patch can sit under it and still be long
#: enough to go wrong: the failures worth preventing here are unmatched brackets
#: and a missing comma deep inside the JSON string, and those scale with total
#: length, not with the longest single hook. Harness-R1 pairs the same 8000
#: ceiling with a target three quarters of it, which is where this comes from.
SOFT_TARGET_SOURCE_CHARS = MAX_SOURCE_CHARS * 3 // 4

def _effect_shapes(profile: EditorProfile) -> dict[str, str]:
    """The JSON each effect kind must take. Only one names a concrete action."""
    return {
        "inject_guidance": '{"kind": "inject_guidance", "message": "<text shown to the policy>"}',
        "transform_context": '{"kind": "transform_context", "observation": "<replacement observation text>"}',
        "normalize_action": profile.normalize_action_example,
        "block_and_reprompt": '{"kind": "block_and_reprompt", "message": "<why, and what to do instead>"}',
    }


#: In the order the reader meets them, which is roughly least to most drastic.
#: Sorting would be tidier and would also reorder the prompt, which invalidates
#: every demonstration collected under the old order.
ACTION_ORDER: tuple[str, ...] = ("add_hook", "replace_hook", "delete_hook", "set_param")

ACTION_SHAPES: dict[str, str] = {
    "add_hook": '- `{"type": "add_hook", "hook": "<hook point>", "hook_id": "<your id>", "code": "<python>"}`',
    "replace_hook": '- `{"type": "replace_hook", "hook_id": "<an installed id>", "code": "<python>"}`',
    "delete_hook": '- `{"type": "delete_hook", "hook_id": "<an installed id>"}`',
    "set_param": '- `{"type": "set_param", "key": "<parameter>", "value": <number>}`',
}

_COUNT_WORDS = {1: "One action type exists", 2: "Two action types exist",
                3: "Three action types exist", 4: "Four action types exist"}


#: The failure to name and the risk to weigh are the same whichever lever the
#: patch pulls; only the middle of the argument changes with it.
_OPENING_BULLET = "1. the recurring failure you are targeting, and how often it appears;"
_CLOSING_BULLET = "the regression risk you are avoiding on episodes that already succeed."

_HOOK_BULLETS = [
    _OPENING_BULLET,
    "2. what you will track in `nb`;",
    "3. which hook owns which part of the logic;",
    f"4. {_CLOSING_BULLET}",
]

_PARAM_BULLETS = [
    _OPENING_BULLET,
    "2. what in the evidence shows the current setting is the thing hurting, "
    "and what value you are moving it to;",
    f"3. {_CLOSING_BULLET}",
]


def _reasoning_shape(enabled: frozenset[str]) -> list[str]:
    """Ask for the reasoning that fits the edits on offer -- all of them.

    A shape that presupposes a hook asks for one. Two of the four bullets have
    no answer for a patch that only moves a parameter: there is no `nb` to
    track and no hook to own anything. A teacher holding the whole action space
    therefore writes a hook every time, which is what the first collection
    found -- zero `set_param` in 36 packets of h0, and eight only from a leg
    where every other action had been withdrawn.

    Those eight cannot simply be relabelled under the full prompt either. They
    answer three bullets it does not ask, so as demonstrations they would teach
    the editor to ignore the format its own prompt requests. Offering both
    shapes is what makes a parameter reachable without a whitelist, and what
    lets one corpus hold demonstrations of each.
    """
    writes_code = bool(enabled & {"add_hook", "replace_hook"})
    if not writes_code:
        return ["Keep the reasoning to three short bullets, with no JSON among them:", "", *_PARAM_BULLETS]
    if "set_param" not in enabled:
        return ["Keep the reasoning to four short bullets, with no JSON among them:", "", *_HOOK_BULLETS]
    return [
        "Keep the reasoning to short bullets, with no JSON among them. Which "
        "shape depends on the patch you are about to write.",
        "",
        "A patch that touches a hook, four bullets:",
        "",
        *_HOOK_BULLETS,
        "",
        "A patch that only moves a parameter, three:",
        "",
        *_PARAM_BULLETS,
    ]


def _enabled_line(allowed: list[str], *, restricted: bool) -> str:
    """Name the enabled actions, and under a restriction, the cost of straying.

    A teacher shown the full hook vocabulary and one line withdrawing most of it
    goes on writing hooks: asked for `set_param` alone, it spent 6 actions on
    `replace_hook` and 6 on `add_hook` against 1 on `set_param`, and every patch
    was rejected. Validation is all-or-nothing, so one stray action costs the
    whole patch -- worth saying, since nothing about the format implies it.
    """
    line = f"Enabled in this configuration: {', '.join(f'`{name}`' for name in allowed)}."
    if not restricted:
        return line
    return (
        f"{line} No other action type is available here, and a patch containing "
        "one is rejected whole -- the actions it does contain are discarded with "
        "it, so a single stray action costs you the entire patch."
    )


def _action_space(allowed: frozenset[str]) -> str:
    names = [name for name in ACTION_ORDER if name in allowed]
    lines = [
        "A patch is a JSON object with an optional `description` and a list of "
        f"`actions` (at most {MAX_ACTIONS}). {_COUNT_WORDS[len(names)]}:",
        "",
        *(ACTION_SHAPES[name] for name in names),
    ]
    return "\n".join(lines)


_HOOK_COUNT_WORDS = {3: "three", 4: "four", 5: "five"}


def _hook_points(profile: EditorProfile) -> str:
    """The hook points this benchmark actually has.

    ALFWorld has no committing action, so offering it `on_before_commit` would be
    offering a position whose hooks could never fire -- and the editor would spend
    patches there. The count in the heading follows, rather than saying "five" in
    a prompt that then lists four.
    """
    shapes = _effect_shapes(profile)
    names = tuple(profile.hook_timing)
    lines = [
        f"The {_HOOK_COUNT_WORDS[len(names)]} hook points, when each runs, and "
        "what it may return:",
        "",
    ]
    for name in names:
        lines.append(f"**`{name}`** — runs {profile.hook_timing[name]}")
        lines.append("")
        for kind in sorted(EFFECT_KINDS[name]):
            lines.append(f"  - `{shapes[kind]}`")
        lines.append("")
    lines.append(
        "Returning `None` means the hook stays out of the way this turn, which is "
        "the right answer most of the time: a hook that speaks every turn drowns "
        "out the turn where it mattered."
    )
    return "\n".join(lines)


def _lifecycle_design(profile: EditorProfile) -> str:
    hard_hooks = (
        "- `on_before_action` and `on_before_commit` — a hard block or rewrite, "
        "and only where the condition is narrow."
        if "on_before_commit" in profile.hook_timing
        else "- `on_before_action` — a hard block or rewrite, and only where the "
        "condition is narrow."
    )
    return "\n".join(
        [
            "Treat a patch as a small runtime program rather than a single rule. One "
            "intervention usually reads best split across the lifecycle, with each "
            "hook owning one part of it:",
            "",
            "- `on_episode_start` — one short reusable instruction, or the initial "
            "`nb` flags.",
            f"- `on_after_feedback` — update `nb` from what the {profile.observation_noun} "
            "just showed. Prefer updating `nb` here over emitting an effect.",
            "- `on_before_decision` — a deduplicated soft hint, once `nb` says the "
            "next subgoal is clear.",
            hard_hooks,
            "",
            "Splitting it that way also keeps each block short, which matters more "
            "than it looks: the code travels as a JSON string, and one unmatched "
            "bracket in a long block costs the entire patch.",
            "",
            profile.lifecycle_stages,
        ]
    )


def _parameters(profile: EditorProfile) -> str:
    lines = ["Tunable parameters, with the range `set_param` accepts:", ""]
    for name, (kind, low, high, default) in param_specs(profile.benchmark).items():
        lines.append(f"- `{name}`: {kind.__name__} in [{low}, {high}], currently defaults to {default}")
    lines.append("")
    lines.append(
        f"The episode additionally clamps steps at {hard_max_steps(profile.benchmark)} "
        f"and blocks at {HARD_MAX_BLOCKS} whatever the parameters say, so raising a "
        "budget to its maximum cannot buy more than every method already shares."
    )
    return "\n".join(lines)


def _sandbox_rules(profile: EditorProfile) -> str:
    forbidden = sorted(node.__name__.lower().replace("def", "") for node in FORBIDDEN_NODES)
    return "\n".join(
        [
            "Hook code runs in a restricted Python subset. Code that breaks any of "
            "these is rejected before a single episode runs, and the patch scores zero:",
            "",
            "- exactly one top-level function `def hook(ctx, nb):`, with that signature "
            f"and no annotations; up to {MAX_HELPERS} further top-level helper functions "
            "are allowed, and nested functions are not",
            f"- no imports. These names are already bound: {', '.join(sorted(SAFE_MODULES))}",
            f"- available builtins: {', '.join(sorted(SAFE_BUILTIN_NAMES))}",
            f"- forbidden syntax: {', '.join(forbidden)}. Loop with `for` over a bounded "
            "sequence; `while` does not exist here",
            "- no name or attribute starting with `_`, and no `getattr`/`eval`/`exec`/"
            "`open`/`print`/`type`",
            "- `try:` must catch `Exception` explicitly and may not use `else` or `finally`",
            f"- at most {MAX_SOURCE_CHARS} characters per hook, and it must return "
            f"within {DEFAULT_TIME_BUDGET_S * 1000:.0f} ms. Aim well under that "
            f"ceiling: keep each hook compact and the patch's Python under about "
            f"{SOFT_TARGET_SOURCE_CHARS} characters in total. Long blocks are where "
            "brackets go unmatched",
            *profile.sandbox_rules,
            f"- text you emit is trimmed to {MAX_EFFECT_TEXT_CHARS} characters",
            "",
            "A hook that raises at runtime is not fatal: it is downgraded to no "
            f"effect. But it also never helps, so a hook that only works on one "
            f"{profile.observation_noun} shape quietly does nothing on the others. "
            "Guard your lookups.",
        ]
    )


def _boundary_rules(profile: EditorProfile) -> str:
    return "\n".join(
        [
            "What a hook may not do, beyond the sandbox:",
            "",
            *profile.boundary_rules,
        ]
    )


def _current_harness(spec: HarnessSpec) -> str:
    lines = [
        f"The harness you are editing is `{spec.name}` ({spec.fingerprint()}), "
        f"with {len(spec.hooks)} installed hook(s).",
        "",
        f"Parameters: {dict(sorted(spec.params.items()))}",
        "",
    ]
    if not spec.hooks:
        lines.append("No hooks are installed.")
        return "\n".join(lines)
    for entry in spec.hooks:
        lines += [
            f"#### `{entry.hook_id}` at `{entry.hook}`",
            "",
            "```python",
            entry.code,
            "```",
            "",
        ]
    return "\n".join(lines).rstrip()


def system_prompt(
    *,
    allowed_actions: Iterable[str] | None = None,
    benchmark: str = DEFAULT_BENCHMARK,
) -> str:
    """The task, the action space, and the rules. Independent of any batch."""
    profile = editor_profile(benchmark)
    enabled = frozenset(allowed_actions) if allowed_actions is not None else ALL_ACTIONS
    allowed = sorted(enabled)
    writes_code = bool(enabled & {"add_hook", "replace_hook"})
    touches_hooks = bool(enabled & {"add_hook", "replace_hook", "delete_hook"})
    sections = [
        f"You are the harness editor for {profile.agent}.",
        "",
        "A *harness* is the runtime wrapped around a fixed language-model policy: it "
        "decides what the policy reads before each decision, may rewrite or refuse "
        "the action the policy chose, and controls the step and context budgets. The "
        "policy itself is frozen and will not be retrained. Your only lever is the "
        f"harness, and your job is to make the same policy {profile.objective} by "
        "editing it.",
        "",
        "You will be shown evidence from a batch of episodes run under the current "
        "harness. Read it for the *pattern* -- what goes wrong repeatedly, and at "
        "which point in an episode -- then emit one patch that addresses it. Your "
        "patch is scored by rerunning that batch, and a second batch of tasks you "
        "were never shown, under the patched harness. Only a change that helps on "
        "both is worth anything.",
        "",
        f"## {profile.environment_heading}",
        "",
        profile.environment,
        "",
        "## Your action space",
        "",
        _action_space(enabled),
        "",
        _enabled_line(allowed, restricted=enabled != ALL_ACTIONS),
        "",
    ]
    if touches_hooks:
        sections += ["## Hook points", "", _hook_points(profile), ""]
    if writes_code:
        sections += ["## How the hooks work together", "", _lifecycle_design(profile), ""]
    if "set_param" in enabled:
        sections += ["## Parameters", "", _parameters(profile), ""]
    if writes_code:
        sections += [
            "## What a hook receives",
            "",
            profile.context_shape,
            "",
            "## Sandbox",
            "",
            _sandbox_rules(profile),
            "",
        ]
    sections += [
        "## Information boundary",
        "",
        _boundary_rules(profile),
        "",
        "## How to answer",
        "",
        "Your thinking block is already open. Continue the reasoning, close it with "
        "`</think>`, then emit exactly one `<patch>` block and nothing after it:",
        "",
        "```",
        "<your reasoning, in the shape set out below>",
        "</think>",
        "<patch>",
        '{"description": "...", "actions": [...]}',
        "</patch>",
        "```",
        "",
        "Do not open another `<think>`: one is already open, and a second one nests. "
        "Do not skip `</think>` either: without it the reasoning and the patch are "
        "one undifferentiated block, and the reasoning is read as part of the answer.",
        "",
    ]
    sections += _reasoning_shape(enabled)
    sections += [
        "",
        "The patch block must contain one JSON object and no prose, no markdown "
        "fences, and no comments."
        + (
            " Python code goes inside the JSON `code` string, so newlines must be "
            "escaped as `\\n`."
            if writes_code
            else ""
        ),
    ]
    return "\n".join(sections)


#: The last thing the editor reads, and the one that says what "one patch"
#: means. It distinguishes a single intervention from a single hook, because
#: those are easy to conflate and conflating them costs either way: several
#: interventions disturb the episodes that were already succeeding, while one
#: intervention crammed into one hook is the long block whose brackets go
#: unmatched.
CLOSING_INSTRUCTION = (
    "Emit one patch that addresses the most costly pattern above. Target one "
    "failure rather than several: every hook you add also runs on the episodes "
    "that were going fine, and a patch that helps the failures while disturbing "
    "the successes measures as nothing. Spreading that one intervention across "
    "the lifecycle hooks costs you nothing, though — what costs you is a second, "
    "speculative intervention, not a second hook."
)


#: The same point for a configuration that cannot write a hook. Left as prose
#: rather than a template over CLOSING_INSTRUCTION: the argument against a
#: second intervention survives, but "spreading it across hooks" has nothing to
#: spread and would read as an invitation to reach for one.
PARAM_CLOSING_INSTRUCTION = (
    "Emit one patch that addresses the most costly pattern above. Target one "
    "failure rather than several: a parameter applies to every episode, "
    "including the ones that were going fine, and a patch that helps the "
    "failures while disturbing the successes measures as nothing. Move the "
    "setting the evidence implicates and leave the rest where they are."
)


def closing_instruction(allowed_actions: Iterable[str] | None = None) -> str:
    enabled = frozenset(allowed_actions) if allowed_actions is not None else ALL_ACTIONS
    if enabled & {"add_hook", "replace_hook"}:
        return CLOSING_INSTRUCTION
    return PARAM_CLOSING_INSTRUCTION


def user_prompt(
    packet: EvidencePacket,
    spec: HarnessSpec,
    *,
    allowed_actions: Iterable[str] | None = None,
) -> str:
    """The current harness plus one batch's evidence."""
    return "\n".join(
        [
            "## The harness as it stands",
            "",
            _current_harness(spec),
            "",
            packet.render_markdown(),
            "",
            "---",
            "",
            closing_instruction(allowed_actions),
        ]
    )


def build_messages(
    packet: EvidencePacket,
    spec: HarnessSpec,
    *,
    allowed_actions: Iterable[str] | None = None,
) -> list[dict[str, str]]:
    """The editor's two messages, for the benchmark the harness belongs to.

    Read off `spec.benchmark` rather than passed in: the prompt describes the
    environment the harness will be run in, and the harness already knows which
    that is. A separate argument could disagree with it, and the failure would be
    an editor confidently patching for the wrong environment.
    """
    return [
        {
            "role": "system",
            "content": system_prompt(
                allowed_actions=allowed_actions, benchmark=spec.benchmark
            ),
        },
        {"role": "user", "content": user_prompt(packet, spec, allowed_actions=allowed_actions)},
    ]


__all__ = [
    "CLOSING_INSTRUCTION",
    "PARAM_CLOSING_INSTRUCTION",
    "SOFT_TARGET_SOURCE_CHARS",
    "build_messages",
    "closing_instruction",
    "system_prompt",
    "user_prompt",
]

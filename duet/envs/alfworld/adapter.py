"""ALFWorld's half of the episode: free-text commands over an admissible set.

Three things make this genuinely unlike WebShop rather than a renamed copy.

The environment publishes the commands it will accept, turn by turn, and they are
appended to every observation the policy reads -- the same choice Harness-R1
makes, and what makes "any mediated action must come from the admissible set" an
enforceable rule rather than a hope. Parsing still does *not* snap a response
onto that set: an inadmissible action is the failure mode the harness exists to
fix, so it has to survive to `in_admissible` where a hook can see it.

There is no committing action. The game ends when it is won, so this adapter
offers four lifecycle points instead of five.

The command vocabulary below is measured, not remembered. It is the verb
distribution of all 1,777 expert walkthroughs in `train_rl` (10,590 steps: go
47.6%, take 20.3%, move 18.5%, open 4.1%, clean 2.9%, cool 2.7%, heat 2.5%, use
1.4%), cross-checked against live `admissible_commands`. Placement is
`move <object> to <place>` -- *not* the `put ... in/on ...` form that much of the
ALFWorld literature uses, because our wrapper chain runs `AlfredDemangler` and
that is the surface form the game actually accepts.
"""

from __future__ import annotations

import re
from typing import Any, Mapping, Sequence

from duet.envs.alfworld.types import META_COMMANDS, Observation
from duet.harness.hooks import (
    HOOK_ON_AFTER_FEEDBACK,
    HOOK_ON_BEFORE_ACTION,
    HOOK_ON_BEFORE_DECISION,
    HOOK_ON_EPISODE_START,
)
from duet.rollout.adapter import fit_text
from duet.rollout.trajectory import END_COMPLETED

#: Environment API documentation, not harness policy, so it is not editable. The
#: same reasoning as WebShop's: without it the policy cannot act at all, and a
#: `delete_hook` ablation would collapse to zero for a reason unrelated to the
#: hook. Everything advisory -- where to search, when to transform, how to
#: recover from a refusal -- belongs to the harness.
ACTION_PROTOCOL = (
    "You are controlling a household robot in a text-based simulation, working to\n"
    "complete one task. Each turn, reply with exactly one command and nothing else.\n"
    "\n"
    "Every observation ends with the commands the simulation will accept right now.\n"
    "Only those work: any other command leaves the world unchanged and still costs\n"
    "you one of your actions.\n"
    "\n"
    "The command forms and what they do:\n"
    "  go to <place>                 -- move to a receptacle or piece of furniture\n"
    "  open <place> / close <place>  -- some receptacles must be opened to see inside\n"
    "  take <object> from <place>    -- pick an object up; you may carry only one\n"
    "  move <object> to <place>      -- put the object you carry down at <place>\n"
    "  heat <object> with <place>    -- e.g. with a microwave\n"
    "  cool <object> with <place>    -- e.g. with a fridge\n"
    "  clean <object> with <place>   -- e.g. with a sinkbasin\n"
    "  use <object>                  -- e.g. switch on a desklamp\n"
    "  examine <object or place>     -- look more closely\n"
    "  look / inventory / help       -- report the current state; these never advance\n"
    "                                   the task, and still cost an action\n"
    "\n"
    "Places and objects are numbered, as in `cabinet 3` or `mug 1`, and the number is\n"
    "part of the name. An object is only listed once you are at the place holding it,\n"
    "so finding one usually means going to several places in turn."
)

#: Lifecycle points this benchmark has. `on_before_commit` is absent: there is no
#: action that submits an answer, so a hook there could never run.
HOOK_NAMES = (
    HOOK_ON_EPISODE_START,
    HOOK_ON_BEFORE_DECISION,
    HOOK_ON_BEFORE_ACTION,
    HOOK_ON_AFTER_FEEDBACK,
)

#: Verbs the game only offers while the robot is carrying something.
_CARRYING_VERBS = frozenset({"move", "heat", "cool", "clean"})

#: Phase labels, named once because `episode_phase` and `trajectory_signals` both
#: have to mean the same thing by "carrying".
PHASE_CARRYING = "carrying"
PHASE_AT_OBJECTS = "at_objects"
PHASE_NAVIGATING = "navigating"

#: Where a rendered observation divides into room prose and the commands on
#: offer. Anything reading back a rendered observation -- the evidence packet
#: budgets the two halves separately -- splits on this, so it lives here with the
#: renderer rather than being spelled twice.
COMMANDS_MARKER = "\n\nAvailable commands: "

#: Prose a response may wrap its command in. Stripped, but the result is *not*
#: matched against the admissible set -- see the module docstring.
_PREFIX_RE = re.compile(
    r"^\s*(?:"
    r"[-*>]\s*"  # bullet or quote marker
    r"|\d+[.)]\s*"  # numbered list
    r"|(?:my\s+)?(?:next\s+)?(?:action|command)\s*[:=]\s*"
    r"|i\s+(?:will|should|shall)\s+"
    r")",
    re.IGNORECASE,
)
_FENCE_RE = re.compile(r"^`{1,3}|`{1,3}$")


def parse_action(raw_response: str) -> str | None:
    """Pull a single command out of a model response.

    The last non-empty line, as on the WebShop side and for the same reason: a
    response that reasons aloud about several candidates ends on its decision.
    Normalisation is deliberately shallow -- lowercase, unwrap prose and fences,
    drop a trailing full stop -- because anything more would quietly repair
    inadmissible actions that the harness is supposed to be measured on.
    """
    # A line that is nothing but a code fence is not the decision, so it must not
    # be the line we take: models routinely close a fenced command on its own line.
    lines = [
        line for line in (raw_response or "").splitlines() if line.strip().strip("`").strip()
    ]
    if not lines:
        return None
    text = _FENCE_RE.sub("", lines[-1].strip()).strip()
    text = _PREFIX_RE.sub("", text)
    text = text.strip().strip('"').strip("'").rstrip(".")
    text = " ".join(text.lower().split())
    return text or None


def action_type(action: str | None) -> str | None:
    """The command verb, which is what the walkthrough vocabulary is keyed on."""
    if not action:
        return None
    head = action.split()
    return head[0] if head else None


def is_admissible(action: str, observation: Observation | None) -> bool:
    """Whether the game will act on this command, by its own published list."""
    if observation is None:
        return False
    return action in observation.admissible


def render_observation(observation: Observation, *, max_chars: int | None = None) -> str:
    """What the policy reads: the room text plus the commands on offer.

    Appending the admissible set is what turns an open-ended command line into a
    decidable choice, and it is why an inadmissible action is a real mistake
    rather than a guess the policy had no way to avoid.

    Which is exactly why the budget cuts room prose and never the list. The list
    sits at the end, where a plain tail truncation would take it first, and the
    policy would then be told to choose from a list it could not see. Room prose
    is the safer thing to lose: the commands largely restate it, since
    `take mug 1 from countertop 1` already says a mug is on the countertop.
    """
    if not observation.admissible:
        return fit_text(observation.text, max_chars)
    tail = f"{COMMANDS_MARKER}{'; '.join(observation.admissible)}"
    if max_chars is None or len(observation.text) + len(tail) <= max_chars:
        return f"{observation.text}{tail}"
    # Only when the list alone overruns the budget is there nothing left to
    # protect. `BENCHMARK_PARAM_SPECS` floors ALFWorld's `max_obs_chars` above the
    # longest rendering measured across every floor plan, so this is unreachable
    # by any setting the editor can choose.
    if len(tail) >= max_chars:
        return fit_text(f"{observation.text}{tail}", max_chars)
    return fit_text(observation.text, max_chars - len(tail)) + tail


def episode_phase(observation: Observation | None) -> str:
    """A coarse phase label, derived only from which verbs are on offer.

    Location would be the natural analogue of WebShop's `page_type`, but the game
    never reports it: tracking it needs cross-turn state, which belongs to the
    harness, not to a stateless adapter. What the admissible set *does* reveal
    without any state is whether the robot is carrying something and whether it is
    standing somewhere with objects to take.
    """
    if observation is None or not observation.admissible:
        # No commands on offer means the game is over, and nothing about the phase
        # can be read off an empty list.
        return ""
    verbs = {command.split()[0] for command in observation.admissible if command}
    if verbs & _CARRYING_VERBS:
        return PHASE_CARRYING
    if "take" in verbs:
        return PHASE_AT_OBJECTS
    return PHASE_NAVIGATING


class ALFWorldAdapter:
    """Binds the state machine to ALFWorld's admissible-command interface."""

    name = "alfworld"
    action_protocol = ACTION_PROTOCOL
    hook_names = HOOK_NAMES
    unparseable_message = (
        "That was not a command. Reply with exactly one command and nothing else, "
        "taken from the list of available commands."
    )
    terminal_end_reason = END_COMPLETED
    #: `info['won']`, and nothing else. There is no credit for getting close.
    binary_reward = True
    signal_counters = ("navigations", "takes", "placements", "looking_around")
    signal_flags = ("carried_something",)

    def instruction_line(self, instruction_text: str) -> str:
        # The frozen `task_text` already reads "Your task is to: ...", so a label
        # in front of it would only repeat the word.
        return instruction_text

    def observation_of(self, payload: Any) -> Observation:
        return payload.observation

    def parse_action(self, raw_response: str) -> str | None:
        return parse_action(raw_response)

    def action_type(self, action: str | None) -> str | None:
        return action_type(action)

    def is_commit(self, action: str) -> bool:
        return False

    def is_admissible(self, action: str, observation: Observation | None) -> bool:
        return is_admissible(action, observation)

    def action_context(self, action: str, observation: Observation | None) -> dict[str, Any]:
        return {
            "raw": action,
            "type": action_type(action),
            "is_commit": False,
            # Named as Harness-R1 names it, so patches and traces stay comparable.
            "in_admissible": is_admissible(action, observation),
            "is_meta": action in META_COMMANDS,
        }

    def observation_text(
        self, observation: Observation | None, *, max_chars: int | None = None
    ) -> str:
        if observation is None:
            return ""
        return render_observation(observation, max_chars=max_chars)

    def observation_kind(self, observation: Observation | None) -> str:
        return episode_phase(observation)

    def observation_context(self, observation: Observation) -> dict[str, Any]:
        return {
            "text": observation.text,
            "admissible": list(observation.admissible),
            "phase": episode_phase(observation),
        }

    def history_context(self, kinds: Sequence[str]) -> Mapping[str, Any]:
        return {"phases": list(kinds)}

    def trajectory_signals(self, turns: Sequence[Any]) -> Mapping[str, Any]:
        """Where the episode's budget went, in the terms this game fails in.

        `looking_around` is the one worth explaining. `look`, `inventory` and
        `help` are admissible at every single turn, they cost an action, and they
        never change the world -- so a policy that is lost can spend a whole
        episode on them while every action it takes is technically legal. Nothing
        in the generic counters catches that: the actions are recognised, and
        `repeated_actions` only sees exact repeats. It is a distinct failure from
        being refused, and the editor cannot address it without seeing it.

        `carried_something` is ALFWorld's analogue of reaching a product page: no
        task can be completed without picking the object up, so an episode that
        never held anything failed at the search rather than at the task.
        """
        verbs = [turn.action_type for turn in turns if turn.action_type]
        return {
            "navigations": sum(1 for verb in verbs if verb == "go"),
            "takes": sum(1 for verb in verbs if verb == "take"),
            "placements": sum(1 for verb in verbs if verb == "move"),
            "looking_around": sum(
                1 for turn in turns if turn.action and turn.action in META_COMMANDS
            ),
            "phases_visited": sorted({turn.page_type for turn in turns if turn.page_type}),
            "carried_something": any(turn.page_type == PHASE_CARRYING for turn in turns),
        }

    def is_terminal(self, observation: Observation | None) -> bool:
        # TextWorld's `done` is authoritative here, and the service keeps the
        # game's own step ceiling far above any harness budget so that `done`
        # cannot mean "out of steps". Nothing about an observation alone ends an
        # episode.
        return False

    def is_success(self, reward: float) -> bool:
        return reward >= 1.0


__all__ = [
    "ACTION_PROTOCOL",
    "HOOK_NAMES",
    "PHASE_AT_OBJECTS",
    "PHASE_CARRYING",
    "PHASE_NAVIGATING",
    "ALFWorldAdapter",
    "action_type",
    "episode_phase",
    "is_admissible",
    "parse_action",
    "render_observation",
]

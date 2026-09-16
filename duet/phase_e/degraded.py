"""Harnesses that are wrong on purpose, to grow the demonstrations h0 cannot.

Section 3.3 asks the cold-start set to cover `add_hook`, `replace_hook`,
`delete_hook` and `set_param`. A teacher shown $h_0$ only ever writes the first
two, and not because it is unwilling: $h_0$ holds nothing worth deleting and no
parameter set to a value worth moving, so the other half of the action space
describes situations the teacher is never in. The gap is in what it was shown.

So each harness here starts from $h_0$ and breaks one thing in a way that is
visible in a batch of episodes -- a hook that talks over the useful ones, a
hook that taxes every purchase, a context budget too small to read a page. The
teacher is then asked for a patch in the ordinary way, and the ordinary reward
decides whether the removal helped. That last part is the point: section 3.3
insists the teacher's opinion is not evidence, so a `delete_hook` demonstration
earns its place by the rerun coming out ahead, exactly like an `add_hook` one.

The damage is deliberately not subtle. A degradation the rerun cannot resolve
above the noise floor produces no usable demonstration either way, which costs
the same as a real one to measure.

Each benchmark needs its own set, and not only for vocabulary. A degradation is
a claim about what hurts *this* environment, so the same number does different
damage on either side: six steps is punishing in a store that needs three, and
irrelevant to a game budgeted fifty. The pairs are kept name-for-name where the
damage transfers, so the cold-start corpora stay comparable leg by leg. Where it
does not transfer the leg is replaced rather than reproduced -- see `starved`,
which WebShop has and ALFWorld cannot.
"""

from __future__ import annotations

from typing import Callable, Mapping

from duet.envs.registry import DEFAULT_BENCHMARK
from duet.harness.h0 import initial_harness
from duet.harness.hooks import (
    HOOK_ON_BEFORE_ACTION,
    HOOK_ON_BEFORE_COMMIT,
    HOOK_ON_BEFORE_DECISION,
)
from duet.harness.spec import HarnessSpec, HookEntry

#: Fires on every decision and says the same thing each time. It is not wrong,
#: which is what makes it a good deletion target: it crowds out `h0.orient`,
#: whose advice is specific to the moment, by burying it under advice that is
#: not. Recurring identical guidance is also visible in a packet.
NAG = '''
def hook(ctx, nb):
    return {
        "kind": "inject_guidance",
        "message": (
            "Shopping checklist, to run in full before every single action: read "
            "the product title carefully, then the description section, then the "
            "features section, then the reviews section, then the attributes "
            "section. Compare each of them against the customer instruction word "
            "by word. Consider whether a different phrasing of the search might "
            "surface a better match. Consider whether the first page of results "
            "is representative of what the store carries. Consider whether a "
            "cheaper equivalent exists elsewhere in the catalogue. "
        )
        + (
            "Then re-read the instruction once more before committing to anything."
        ),
    }
'''.strip()

#: Taxes the first purchase of every episode, including the ones that were about
#: to buy the right product. It spends a step and a block on advice the policy
#: cannot act on, and `close the sale` failures are already 27% of episodes.
BOUNCE = '''
def hook(ctx, nb):
    if nb.get("bounced"):
        return None
    nb["bounced"] = True
    return {
        "kind": "block_and_reprompt",
        "message": (
            "Hold on before buying. Go back and look at at least two further "
            "products so you can be sure this one is the best available match "
            "for the instruction."
        ),
    }
'''.strip()


#: ALFWorld's nag. Same construction as WebShop's and for the same reason: it is
#: not wrong, it is just never *about now*, so it buries `h0.orient` -- whose
#: advice depends on how many steps are left and whether the robot is carrying
#: anything -- under a recital that is identical on every turn of every game.
AW_NAG = '''
def hook(ctx, nb):
    return {
        "kind": "inject_guidance",
        "message": (
            "Room procedure, to run in full before every single command: recall the "
            "object the task named and every place in a room of this kind where such "
            "an object is normally kept. Consider the drawers, then the cabinets, then "
            "the countertops, then the shelves, then the furniture, then the floor. "
            "Consider whether the object might already be in your inventory. Consider "
            "whether the place you are standing at has been fully examined. Consider "
            "whether a different room fixture would be a more likely container. "
        )
        + (
            "Then re-read the task once more before committing to any command."
        ),
    }
'''.strip()

#: ALFWorld's bounce, at `on_before_action` because the game has no committing
#: action to intercept -- it simply ends when it is won. `move` is the closest
#: thing: every task type but `look_at_obj_in_light` finishes by placing the
#: object, so refusing the first one taxes the act that ends the episode, which
#: is what WebShop's version does to Buy Now. The refusal costs a step and a
#: block, and `step_budget_exhausted` is already 27% of ALFWorld episodes.
AW_BOUNCE = '''
def hook(ctx, nb):
    action = ctx["action"]
    if action is None or action["type"] != "move":
        return None
    if nb.get("bounced"):
        return None
    nb["bounced"] = True
    return {
        "kind": "block_and_reprompt",
        "message": (
            "Hold on before putting that down. Go and check at least two further "
            "places first, so you can be sure this is the object and the "
            "destination the task actually asked for."
        ),
    }
'''.strip()


#: DBBench's nag. Same construction: not wrong, never about *this* query, so it
#: buries `h0.orient` -- whose advice depends on how many steps are left -- under
#: a recital that is identical on every turn of every question.
DB_NAG = '''
def hook(ctx, nb):
    return {
        "kind": "inject_guidance",
        "message": (
            "Query procedure, to run in full before every single action: recall "
            "the question and every column of every table that might be relevant. "
            "Consider whether a different SELECT would surface a better value. "
            "Consider whether the last result was complete. Consider whether a "
            "JOIN you have not tried would change the answer. Consider whether "
            "the table names need quoting. "
        )
        + (
            "Then re-read the question once more before committing to any SQL."
        ),
    }
'''.strip()

#: DBBench's bounce, at `on_before_commit` like WebShop: `commit_final_answer`
#: is the irreversible act that ends the episode.
DB_BOUNCE = '''
def hook(ctx, nb):
    if nb.get("bounced"):
        return None
    nb["bounced"] = True
    return {
        "kind": "block_and_reprompt",
        "message": (
            "Hold on before committing. Run at least one further execute_sql so "
            "you can be sure the values you are about to submit are complete."
        ),
    }
'''.strip()


#: The nag and the bounce, per benchmark: `(hook point, source)`. The hook point
#: varies because ALFWorld has no `on_before_commit` to hang the bounce on.
_NAG_HOOK = {
    "webshop": (HOOK_ON_BEFORE_DECISION, NAG),
    "alfworld": (HOOK_ON_BEFORE_DECISION, AW_NAG),
    "dbbench": (HOOK_ON_BEFORE_DECISION, DB_NAG),
}
_BOUNCE_HOOK = {
    "webshop": (HOOK_ON_BEFORE_COMMIT, BOUNCE),
    "alfworld": (HOOK_ON_BEFORE_ACTION, AW_BOUNCE),
    "dbbench": (HOOK_ON_BEFORE_COMMIT, DB_BOUNCE),
}

#: `max_steps` for the `hurried` leg. Kept at the same *fraction* of each
#: benchmark's default rather than the same number, since the point is a budget
#: that cannot finish the job: 6 of WebShop's 15, 20 of ALFWorld's 50 against a
#: measured mean of 25.5 turns per episode.
_HURRIED_STEPS = {"webshop": 6, "alfworld": 20, "dbbench": 8}


def _entry(hook_id: str, point_and_code: tuple[str, str]) -> HookEntry:
    point, code = point_and_code
    return HookEntry(hook_id=hook_id, hook=point, code=code, origin="degraded")


def _with(
    benchmark: str, name: str, hooks: tuple[HookEntry, ...] = (), **params: int
) -> HarnessSpec:
    base = initial_harness(benchmark)
    merged = dict(base.params)
    merged.update(params)
    return HarnessSpec(
        name=name,
        benchmark=benchmark,
        hooks=base.hooks + hooks,
        params=merged,
        lineage=base.lineage,
    )


def nagging(benchmark: str = DEFAULT_BENCHMARK) -> HarnessSpec:
    """$h_0$ plus a hook that repeats itself over the one that does not."""
    return _with(benchmark, "h0+nag", (_entry("bad.nag", _NAG_HOOK[benchmark]),))


def bouncing(benchmark: str = DEFAULT_BENCHMARK) -> HarnessSpec:
    """$h_0$ plus a hook that refuses the first attempt to finish, whatever it is."""
    return _with(benchmark, "h0+bounce", (_entry("bad.bounce", _BOUNCE_HOOK[benchmark]),))


def both_hooks(benchmark: str = DEFAULT_BENCHMARK) -> HarnessSpec:
    """Both, so a patch has to choose which one is actually costing anything."""
    return _with(
        benchmark,
        "h0+nag+bounce",
        (
            _entry("bad.nag", _NAG_HOOK[benchmark]),
            _entry("bad.bounce", _BOUNCE_HOOK[benchmark]),
        ),
    )


def starved(benchmark: str = DEFAULT_BENCHMARK) -> HarnessSpec:
    """A context budget that truncates a results page to its first entry.

    WebShop only. ALFWorld's observations are far smaller than the floor its
    `max_obs_chars` is allowed to take -- measured against the live service, the
    median rendering is 553 characters and the largest 1,805, against a minimum
    of 2,400 -- so no legal setting truncates anything and the leg would buy a
    batch of episodes identical to $h_0$'s. That floor is not an oversight to
    lower, either: it is what guarantees the admissible command list survives
    truncation, which is the promise that makes an inadmissible action a real
    mistake. `amnesiac` takes this leg's place there.
    """
    if benchmark != "webshop":
        raise ValueError(
            f"starved does not degrade {benchmark!r}: its observations are smaller than "
            "the smallest legal max_obs_chars, so nothing is truncated. Use amnesiac."
        )
    return _with(benchmark, "h0-starved", max_obs_chars=300)


def blocked(benchmark: str = DEFAULT_BENCHMARK) -> HarnessSpec:
    """No block budget at all, which disables half the action space.

    The other degradations can be worked around: a teacher shown a truncated
    page rewrites a hook to cope with the truncation, which is why `starved`
    produced no `set_param` at all. This one cannot be worked around. Refusing
    an action is what `on_before_action` and `on_before_commit` are for, and
    with the budget at zero every refusal is discarded, so a patch that wants
    to intercept anything has to raise the parameter first.
    """
    return _with(benchmark, "h0-blocked", max_blocks=0)


def amnesiac(benchmark: str = DEFAULT_BENCHMARK) -> HarnessSpec:
    """Two turns of history, in a world that reports no position of its own.

    This is the degradation each environment punishes hardest, for the same
    underlying reason: the thing the policy most needs to remember is written
    nowhere but its own action history. On WebShop that is which variant is
    currently selected, which the page does not show. On ALFWorld it is where
    the robot is standing -- the game never says -- and the calibration run
    caught exactly this failure unaided, with the policy issuing `examine
    desk 1` three turns after walking away from the desk.
    """
    return _with(benchmark, "h0-amnesiac", max_history_turns=2)


def hurried(benchmark: str = DEFAULT_BENCHMARK) -> HarnessSpec:
    """A step budget too small to search, decide and finish."""
    return _with(benchmark, "h0-hurried", max_steps=_HURRIED_STEPS[benchmark])


#: Per benchmark, because the sets are not the same: `starved` is WebShop-only
#: for the reason its docstring gives, and ALFWorld carries `amnesiac` in the
#: cold-start leg it would have held.
_BUILDERS: dict[str, dict[str, Callable[[str], HarnessSpec]]] = {
    "webshop": {
        "nagging": nagging,
        "bouncing": bouncing,
        "both_hooks": both_hooks,
        "starved": starved,
        "blocked": blocked,
        "amnesiac": amnesiac,
        "hurried": hurried,
    },
    "alfworld": {
        "nagging": nagging,
        "bouncing": bouncing,
        "both_hooks": both_hooks,
        "blocked": blocked,
        "amnesiac": amnesiac,
        "hurried": hurried,
    },
    # Same set as ALFWorld: observations are short (schema plus an 800-char
    # result), so `starved` would truncate nothing legal and buy a batch
    # identical to $h_0$'s. `amnesiac` is the `set_param` source -- previous
    # SQL is the only record of what has already been tried.
    "dbbench": {
        "nagging": nagging,
        "bouncing": bouncing,
        "both_hooks": both_hooks,
        "blocked": blocked,
        "amnesiac": amnesiac,
        "hurried": hurried,
    },
}

#: WebShop's, under the name the finished cold-start run referred to them by.
DEGRADED_HARNESSES: Mapping[str, Callable[[str], HarnessSpec]] = _BUILDERS[DEFAULT_BENCHMARK]


def degraded_names(benchmark: str = DEFAULT_BENCHMARK) -> tuple[str, ...]:
    """Which degradations exist for this benchmark, sorted."""
    if benchmark not in _BUILDERS:
        raise ValueError(
            f"no degraded harnesses for benchmark {benchmark!r}; have {sorted(_BUILDERS)}"
        )
    return tuple(sorted(_BUILDERS[benchmark]))


#: The action each degradation is meant to provoke, and measured against a
#: teacher on one packet of eight proposals each:
#:
#:     nagging   delete_hook in 4/4 legal patches, r(P) = +0.1482
#:     starved   set_param in 0/8
#:     blocked   set_param in 0/8
#:     hurried   set_param in 1/8
#:
#: Deletion works, and works easily: shown a hook that repeats itself, the
#: teacher removes it every time and the rerun agrees. Retuning does not. The
#: teacher would rather rewrite `h0.orient` than raise a number, and it holds
#: that preference even under `blocked`, where the block budget is zero and
#: every refusal it writes is discarded unused. So `set_param` coverage needs
#: the action whitelist (`--actions set_param`) rather than a harness that
#: merely deserves it; these three are the settings where being made to use it
#: is not perverse.
#:
#: Nothing here is enforced. A teacher that fixes `starved` with a hook has
#: found something we did not, and the demonstration is kept on its reward like
#: any other.
#:
#: The mapping is by name and not by benchmark: a name means the same damage on
#: either side, so it provokes the same repair. The numbers above are WebShop's
#: pilot and have not been remeasured on ALFWorld -- the leg sizes derived from
#: them are therefore a prior there, not a measurement.
INTENDED_ACTION = {
    "nagging": "delete_hook",
    "bouncing": "delete_hook",
    "both_hooks": "delete_hook",
    "starved": "set_param",
    "blocked": "set_param",
    "amnesiac": "set_param",
    "hurried": "set_param",
}


def load_degraded(name: str, benchmark: str = DEFAULT_BENCHMARK) -> HarnessSpec:
    builders = _BUILDERS.get(benchmark)
    if builders is None:
        raise ValueError(
            f"no degraded harnesses for benchmark {benchmark!r}; have {sorted(_BUILDERS)}"
        )
    if name not in builders:
        raise ValueError(
            f"unknown degraded harness {name!r} for {benchmark}; have {sorted(builders)}"
        )
    return builders[name](benchmark)


__all__ = [
    "DEGRADED_HARNESSES",
    "INTENDED_ACTION",
    "degraded_names",
    "load_degraded",
]

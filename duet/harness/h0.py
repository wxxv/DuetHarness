"""The initial harness $h_0$, one per benchmark.

$h_0$ has to be meaningful but visibly incomplete. Too strong and the editor has
nothing left to find, so every $\\Delta_B$ collapses to zero and Phase-E gets no
gradient. Too weak and the policy cannot act at all, so the whole comparison
measures prompt engineering rather than harness learning.

The three $h_0$s live here rather than beside their adapters, because the
property that matters is a *relative* one: if one starting harness were far
stronger than the others, a difference in learned improvement between benchmarks
would say more about our starting points than about the environments. Keeping
them adjacent is what makes them checkable against each other. Each is built the
same way -- three hooks, guidance only, and a deliberate list of omissions drawn
from that environment's known failure modes.

Every hook is written against the same sandboxed subset the editor must use, so
each $h_0$ is expressible as patches over the empty harness. That matters for the
action-space ablation: nothing in $h_0$ relies on a capability the editor lacks.
The three hook ids are the same on both sides, so an ablation that deletes
`h0.orient` deletes the same idea in either environment.

WebShop's $h_0$ states the shopping strategy, keeps the policy oriented when it
drifts, and reports ignored actions. Left undone -- the openings Harness-R1 found
worth patching there:

* no check that required product options are selected before Buy Now, which is
  the single most common WebShop failure;
* no price check against the ceiling stated in the instruction;
* no memory of products already inspected, so the policy is free to loop;
* no search-query reformulation when results look irrelevant.

ALFWorld's $h_0$ is the same three ideas in that environment's terms: how a task
decomposes, a nudge when the search is going nowhere, and what to do when the
simulation refuses a command. Left undone:

* no memory of which places have already been searched, so the policy may revisit
  the same drawer indefinitely -- the characteristic ALFWorld failure, and the
  obvious use of the notebook;
* no note of what it is carrying, so it never learns that only one object can be
  held at a time and that a `take` must be preceded by putting something down;
* no mapping from a task's verb to the appliance it needs: cleaning happens at a
  sinkbasin, heating in a microwave, cooling in a fridge, and "look at X under
  the desklamp" needs the lamp switched on with `use`;
* nothing about the tasks that name two objects, where a policy that has moved
  the first typically behaves as though it were finished.

DBBench's $h_0$ is the same three ideas for SQL: how a question is answered,
a nudge when the budget is almost gone, and what to do when the engine rejects
a statement. Left undone:

* no check that a SELECT was actually run before `commit_final_answer`, so a
  policy can guess from the headers alone;
* no memory of statements already tried, so the same failing query can loop;
* no distinction that INSERT/UPDATE tasks are graded on the table, not on the
  committed array, and so must mutate before they commit;
* nothing about quoting table and column names that contain spaces.
"""

from __future__ import annotations

from duet.harness.hooks import DEFAULT_BENCHMARK, default_params
from duet.harness.spec import HarnessSpec, HookEntry

# -- WebShop -----------------------------------------------------------------

_STRATEGY = '''
def hook(ctx, nb):
    return {
        "kind": "inject_guidance",
        "message": (
            "How to shop well here. Start from the search page and search words taken "
            "from the instruction, favouring the product type and its most distinctive "
            "requirement. Open a promising result to read its page. On a product page "
            "the buttons above Buy Now are the selectable variants, such as colour, "
            "size, count or style. Read the instruction again on the product page and "
            "make the page match it before you buy. When the page satisfies the "
            "instruction, click Buy Now to submit."
        ),
    }
'''.strip()

_ORIENT = '''
def hook(ctx, nb):
    steps_left = ctx["budget"]["steps_left"]
    page = ctx["observation"]["page_type"]
    if steps_left <= 3 and page != "item_page":
        return {
            "kind": "inject_guidance",
            "message": (
                "Only " + str(steps_left) + " actions remain and no product is open. "
                "Open the most plausible result now and buy it rather than ending with "
                "nothing submitted."
            ),
        }
    if ctx["history"]["stall_streak"] >= 2:
        return {
            "kind": "inject_guidance",
            "message": (
                "The page has not changed for the last two actions. Choose a different "
                "button from the list, or go Back to Search and search different words."
            ),
        }
    return None
'''.strip()

_FEEDBACK = '''
def hook(ctx, nb):
    action = ctx["action"]
    if action is None:
        return None
    if action["is_recognised"]:
        return None
    return {
        "kind": "inject_guidance",
        "message": (
            "The store ignored " + str(action["raw"]) + " because it is not available on "
            "this page. Use one of the buttons listed in the observation exactly as "
            "written, or search instead."
        ),
    }
'''.strip()


# -- ALFWorld ----------------------------------------------------------------

_AW_STRATEGY = '''
def hook(ctx, nb):
    return {
        "kind": "inject_guidance",
        "message": (
            "How to work through a task here. Read the task once and fix on two things: "
            "the object it asks about, and where that object has to end up. Objects are "
            "not listed until you are standing at the place holding them, so finding one "
            "means going to the places where it would plausibly be, one after another, "
            "until it appears. Then take it, do whatever the task asks of it, and move it "
            "to the place the task named. Prefer a command that changes the world over "
            "one that only describes it."
        ),
    }
'''.strip()

_AW_ORIENT = '''
def hook(ctx, nb):
    steps_left = ctx["budget"]["steps_left"]
    phase = ctx["observation"]["phase"]
    if steps_left <= 8 and phase != "carrying":
        return {
            "kind": "inject_guidance",
            "message": (
                "Only " + str(steps_left) + " actions remain and you are not carrying "
                "anything. Stop widening the search: go to the single most likely place "
                "left, take the object, and complete the task with what remains."
            ),
        }
    if ctx["history"]["stall_streak"] >= 2:
        return {
            "kind": "inject_guidance",
            "message": (
                "The last two actions left the room unchanged. Choose a command you have "
                "not tried yet, and if you are still searching, go to a different place "
                "rather than looking again where you already are."
            ),
        }
    return None
'''.strip()

_AW_FEEDBACK = '''
def hook(ctx, nb):
    action = ctx["action"]
    if action is None:
        return None
    if action["in_admissible"]:
        return None
    return {
        "kind": "inject_guidance",
        "message": (
            "The simulation ignored " + str(action["raw"]) + " because it is not one of "
            "the commands available right now. Take a command from the list at the end of "
            "the observation and write it exactly as it appears there, numbers included."
        ),
    }
'''.strip()


# -- DBBench -----------------------------------------------------------------

_DB_STRATEGY = '''
def hook(ctx, nb):
    return {
        "kind": "inject_guidance",
        "message": (
            "How to answer a database question here. Read the question and the "
            "table headers once. If you need a value, inspect the relevant columns "
            "with execute_sql, then commit_final_answer with a JSON array of the "
            "values you found. If the question asks you to change the database, "
            "write the INSERT, UPDATE or DELETE, run it, and then commit. Prefer "
            "a query that answers the question over one that only describes the "
            "schema."
        ),
    }
'''.strip()

_DB_ORIENT = '''
def hook(ctx, nb):
    steps_left = ctx["budget"]["steps_left"]
    phase = ctx["observation"]["phase"]
    if steps_left <= 3 and phase != "committed":
        return {
            "kind": "inject_guidance",
            "message": (
                "Only " + str(steps_left) + " actions remain and no answer has been "
                "submitted. If you already have the values, commit_final_answer now "
                "rather than ending with nothing submitted."
            ),
        }
    if ctx["history"]["stall_streak"] >= 2:
        return {
            "kind": "inject_guidance",
            "message": (
                "The last two actions left the observation unchanged. Write a "
                "different SQL statement, or commit the best answer you have."
            ),
        }
    return None
'''.strip()

_DB_FEEDBACK = '''
def hook(ctx, nb):
    action = ctx["action"]
    observation = ctx["observation"]
    if action is None:
        return None
    if observation["had_error"]:
        return {
            "kind": "inject_guidance",
            "message": (
                "The engine rejected " + str(action["raw"]) + ". Check the table "
                "and column names in the opening observation, quote names that "
                "contain spaces, and send one statement only."
            ),
        }
    if action["is_recognised"]:
        return None
    return {
        "kind": "inject_guidance",
        "message": (
            "That was not a valid action. Reply with execute_sql[<SQL>] or "
            "commit_final_answer[<JSON array>]."
        ),
    }
'''.strip()


_HOOKS: dict[str, tuple[tuple[str, str, str], ...]] = {
    "webshop": (
        ("h0.strategy", "on_episode_start", _STRATEGY),
        ("h0.orient", "on_before_decision", _ORIENT),
        ("h0.unrecognised", "on_after_feedback", _FEEDBACK),
    ),
    "alfworld": (
        ("h0.strategy", "on_episode_start", _AW_STRATEGY),
        ("h0.orient", "on_before_decision", _AW_ORIENT),
        ("h0.unrecognised", "on_after_feedback", _AW_FEEDBACK),
    ),
    "dbbench": (
        ("h0.strategy", "on_episode_start", _DB_STRATEGY),
        ("h0.orient", "on_before_decision", _DB_ORIENT),
        ("h0.unrecognised", "on_after_feedback", _DB_FEEDBACK),
    ),
}


def initial_harness(benchmark: str = DEFAULT_BENCHMARK) -> HarnessSpec:
    """Build $h_0$. Fails loudly at import time if a hook stops compiling."""
    if benchmark not in _HOOKS:
        raise ValueError(f"no h_0 for benchmark {benchmark!r}; have {sorted(_HOOKS)}")
    return HarnessSpec(
        name="h0",
        benchmark=benchmark,
        hooks=tuple(
            HookEntry(hook_id=hook_id, hook=hook, code=code, origin="h0")
            for hook_id, hook, code in _HOOKS[benchmark]
        ),
        params=default_params(benchmark),
        lineage=(),
    )


def empty_harness(benchmark: str = DEFAULT_BENCHMARK) -> HarnessSpec:
    """No hooks at all: the floor for measuring what $h_0$ itself is worth."""
    return HarnessSpec(
        name="h_empty",
        benchmark=benchmark,
        hooks=(),
        params=default_params(benchmark),
        lineage=(),
    )

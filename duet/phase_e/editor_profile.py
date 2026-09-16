"""What the editor's prompt says that depends on which environment it is editing.

`prompt.py` derives everything it can from `hooks.py`, `sandbox.py` and
`patch.py`, so that a constraint is never written down twice. The remainder is
irreducibly about one environment: what the policy's actions look like, what a
`ctx` block contains, which stages an episode moves through, and what the grader
knows that a hook must not. None of that is derivable, and all of it changes with
the benchmark.

Both profiles live here, adjacent, for the reason both $h_0$s do. A prompt that
explains WebShop well and ALFWorld poorly would make the two benchmarks' learned
improvements incomparable, and the difference would read as a fact about the
environments. Keeping them side by side is what makes "are these equally
informative?" a question someone can actually check.

WebShop's fields are verbatim what its prompt has always said. The SFT corpus was
written against that wording and the editor's format-validity rate is a property
of it, so `tests/test_golden_editor_prompt.py` pins the rendering byte for byte.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from duet.envs.alfworld.adapter import COMMANDS_MARKER
from duet.harness.hooks import (
    HOOK_ON_AFTER_FEEDBACK,
    HOOK_ON_BEFORE_ACTION,
    HOOK_ON_BEFORE_COMMIT,
    HOOK_ON_BEFORE_DECISION,
    HOOK_ON_EPISODE_START,
)


@dataclass(frozen=True)
class EditorProfile:
    """The environment-shaped half of the editor's prompt."""

    benchmark: str
    #: How the opening sentence names the thing being edited, and what improving
    #: it means: "You are the harness editor for {agent}" / "make the same policy
    #: {objective} by editing it".
    agent: str
    objective: str
    #: Heading and body of the section that explains the environment's own rules.
    environment_heading: str
    environment: str
    #: When each hook runs, in the episode's own words. Keyed by hook name; only
    #: the hooks this benchmark has need appear.
    hook_timing: dict[str, str]
    #: The `normalize_action` effect's example, which has to show a real action.
    normalize_action_example: str
    #: The `ctx` dict a hook receives, as the editor is shown it.
    context_shape: str
    #: The paragraph closing "how the hooks work together", which names the stages
    #: an episode moves through -- the thing `nb` is usually used to track.
    lifecycle_stages: str
    #: Sandbox bullets that only make sense for this environment.
    sandbox_rules: tuple[str, ...] = ()
    #: What a hook may not do beyond the sandbox. Wholly environment-specific:
    #: it describes this grader.
    boundary_rules: tuple[str, ...] = ()
    #: How the evidence packet words the rate of episodes that reached the
    #: environment's committing action. Empty where there is no such action
    #: distinct from finishing, in which case the end-reason tally above it
    #: already carries the number and the line is dropped.
    submitted_line: str = ""
    #: How the packet marks an action the environment did not act on.
    ignored_action_note: str = ""
    #: What one unit of what the policy reads is called, in the two places the
    #: shared prose has to name it.
    observation_noun: str = "observation"
    #: Share of the packet's per-observation budget each observation kind is worth.
    #: Kinds are the adapter's `observation_kind` labels; anything unlisted gets
    #: `default_observation_share`.
    observation_shares: dict[str, float] = field(default_factory=dict)
    default_observation_share: float = 0.5
    #: Substring at which a rendered observation divides into disposable context
    #: and a part that must survive truncation, with the latter budgeted first.
    #: Empty where the whole observation is one piece and the head is what matters.
    essential_marker: str = ""
    #: Whether task identity in the evidence has to be aliased before the editor
    #: sees it. WebShop's product ids are copyable answers; ALFWorld's object
    #: names are not.
    aliases_task_identity: bool = False


# -- WebShop -----------------------------------------------------------------

_WEBSHOP_ENVIRONMENT = (
    "The policy acts with `search[query]` and `click[button text]`. Only the "
    "search page has a search bar. On a results page a product is opened by its "
    "id. `Buy Now` exists only on a product page and ends the episode. An action "
    "naming a button that is not on the current page is silently ignored: the "
    "page does not change and the attempt still costs a step.\n"
    "\n"
    "One property of this store matters more than any other and is easy to miss: "
    "**a product page never shows which variant is currently selected**. Clicking "
    "`black` on a page offering `black` and `white` returns a page whose text is "
    "identical to the one before. Neither the policy nor a hook can read the "
    "selection off the page; the only record is `ctx['history']['actions']`."
)

_WEBSHOP_CONTEXT_SHAPE = """```
ctx = {
  "hook": "<the hook point currently running>",
  "task": {"instruction_text": "<the customer instruction, verbatim>"},
  "action": None or {          # present for on_before_action / on_before_commit
    "raw": "click[buy now]",
    "type": "click" or "search",
    "arg": "buy now",
    "is_commit": True if this action submits the purchase,
    "is_recognised": True if the store will act on it,
  },
  "observation": {
    "text": "<the page text>",
    "page_type": "index" | "search_results" | "item_page" | "item_sub_page" | "done",
    "clickables": ["back to search", "< prev", "description", "features",
                   "reviews", "buy now", "<variant>", ...],
    "has_search_bar": True only on the search page,
  },
  "history": {
    "turn": <turns so far>,
    "actions": ["search[...]", "click[...]", ...],   # every action, in order
    "last_action": "<the previous action or None>",
    "action_types": {"search": n, "click": m},
    "page_types": ["index", "search_results", ...],
    "repeated_actions": <count of actions issued more than once>,
    "unrecognised_actions": <count the store ignored>,
    "unrecognised_streak": <consecutive ignored actions>,
    "blocked_actions": <count this harness has blocked>,
    "stall_streak": <consecutive steps whose observation did not change>,
  },
  "budget": {"max_steps": n, "steps_used": n, "steps_left": n,
             "max_blocks": n, "blocks_used": n, "blocks_left": n},
  "harness_state": {"fired": {...}, "effects": {...}, "failures": {...}},
  "params": {<the harness parameters listed above>},
}

nb = {}   # a plain dict, shared by every hook within one episode and empty at
          # its start. Mutate it to remember something across turns.
```"""

WEBSHOP = EditorProfile(
    benchmark="webshop",
    agent="a text-based shopping agent",
    objective="shop better",
    environment_heading="The store",
    environment=_WEBSHOP_ENVIRONMENT,
    hook_timing={
        HOOK_ON_EPISODE_START: (
            "once, before the first decision. Whatever it injects is folded into the "
            "system message and stays visible for the whole episode."
        ),
        HOOK_ON_BEFORE_DECISION: (
            "before every sampled action, after the previous observation is in hand. "
            "This is the only place that can rewrite what the policy is about to read."
        ),
        HOOK_ON_BEFORE_ACTION: (
            "after the action is parsed, before it reaches the store. It can rewrite "
            "the action or refuse it and make the policy answer again."
        ),
        HOOK_ON_AFTER_FEEDBACK: (
            "after the store responds, before the next decision is prepared. It sees "
            "the outcome of the action that just ran."
        ),
        HOOK_ON_BEFORE_COMMIT: (
            "only for `click[Buy Now]`, the irreversible action that ends the episode "
            "and submits the product. It runs after on_before_action."
        ),
    },
    normalize_action_example='{"kind": "normalize_action", "action": "search[...] or click[...]"}',
    context_shape=_WEBSHOP_CONTEXT_SHAPE,
    lifecycle_stages=(
        "An episode moves through recognisable stages — searching, reading a "
        "results page, inspecting a product, selecting options, checking the "
        "instruction's price ceiling, buying. Naming the stage in `nb` and "
        "advancing it in `on_after_feedback` is usually what lets a later hook "
        "fire at one moment and stay quiet everywhere else."
    ),
    sandbox_rules=(
        "- no product id literal (a code like B01ABCDEFG). A hook that names one "
        "has memorised an answer instead of expressing a policy",
    ),
    boundary_rules=(
        "- It cannot see the grader. There is no target product, no required "
        "attribute list, no parsed price ceiling. `ctx` holds only what the "
        "policy itself could see at that moment.",
        "- The price ceiling is a near miss worth naming: it is written into the "
        "instruction in words (`price lower than 80.00 dollars`), so parsing it "
        "out of `instruction_text` is fair game. What does not exist is a "
        "pre-parsed number.",
        "- Do not hard-code anything task-specific. A hook is run against tasks it "
        "has never seen, and product ids in the evidence have been replaced by "
        "aliases like `[PRODUCT_1]` precisely so they cannot be copied into code.",
        "- Do not try to score the purchase. You improve how the policy attempts "
        "the task; you do not decide whether it succeeded.",
    ),
    submitted_line="submitted a purchase",
    ignored_action_note="the store ignored this action",
    observation_noun="page",
    # Pages are not worth the same. A product page carries the variants and the
    # price, which is where nearly every harness decision is made. A results page
    # carries fifty product names, of which the first few establish what the query
    # returned and the rest crowd out other episodes. The search page carries
    # nothing but the instruction and a text box.
    observation_shares={
        "index": 0.0,
        "search_results": 0.35,
        "item_page": 1.0,
        "item_sub_page": 0.4,
        "done": 0.0,
    },
    aliases_task_identity=True,
)


# -- ALFWorld ----------------------------------------------------------------

_ALFWORLD_ENVIRONMENT = (
    "The policy drives a household robot through one room, one command per turn. "
    "Every observation ends with the exact list of commands the simulation will "
    "accept at that moment, and only those work: anything else leaves the world "
    "unchanged and still costs a step. The commands are `go to <place>`, "
    "`open`/`close <place>`, `take <object> from <place>`, `move <object> to "
    "<place>`, `heat`/`cool`/`clean <object> with <place>`, `use <object>`, "
    "`examine`, and the three that only report — `look`, `inventory`, `help`. "
    "Reward is a single bit: the task is completed or it is not, with no partial "
    "credit for getting close.\n"
    "\n"
    "Two properties matter more than the rest. **An object is invisible until the "
    "robot stands at the place holding it**, so finding one means visiting places "
    "in turn, and nothing in the room text says where to look; the only record of "
    "where the robot has already been is `ctx['history']['actions']`. And **the "
    "robot carries one object at a time**, so a `take` while holding something is "
    "not offered, which is a common way for an otherwise sensible plan to stall."
)

_ALFWORLD_CONTEXT_SHAPE = """```
ctx = {
  "hook": "<the hook point currently running>",
  "task": {"instruction_text": "<the task, verbatim: 'Your task is to: ...'>"},
  "action": None or {              # present for on_before_action
    "raw": "take mug 1 from countertop 1",
    "type": "take",                # the command's verb
    "in_admissible": True if the simulation will act on it,
    "is_meta": True for look / inventory / help,
    "is_commit": always False; this environment has no submitting action,
  },
  "observation": {
    "text": "<the room text, without the command list>",
    "admissible": ["go to cabinet 1", "take mug 1 from countertop 1", ...],
    "phase": "navigating" | "at_objects" | "carrying",
  },
  "history": {
    "turn": <turns so far>,
    "actions": ["go to desk 1", "take mug 1 from desk 1", ...],  # every action, in order
    "last_action": "<the previous action or None>",
    "action_types": {"go": n, "take": m, ...},
    "phases": ["navigating", "at_objects", ...],
    "repeated_actions": <count of actions issued more than once>,
    "unrecognised_actions": <count the simulation ignored>,
    "unrecognised_streak": <consecutive ignored actions>,
    "blocked_actions": <count this harness has blocked>,
    "stall_streak": <consecutive steps whose observation did not change>,
  },
  "budget": {"max_steps": n, "steps_used": n, "steps_left": n,
             "max_blocks": n, "blocks_used": n, "blocks_left": n},
  "harness_state": {"fired": {...}, "effects": {...}, "failures": {...}},
  "params": {<the harness parameters listed above>},
}

nb = {}   # a plain dict, shared by every hook within one episode and empty at
          # its start. Mutate it to remember something across turns.
```"""

ALFWORLD = EditorProfile(
    benchmark="alfworld",
    agent="a household robot in a text-based simulation",
    objective="complete household tasks more often",
    environment_heading="The simulation",
    environment=_ALFWORLD_ENVIRONMENT,
    hook_timing={
        HOOK_ON_EPISODE_START: (
            "once, before the first decision. Whatever it injects is folded into the "
            "system message and stays visible for the whole episode."
        ),
        HOOK_ON_BEFORE_DECISION: (
            "before every sampled action, after the previous observation is in hand. "
            "This is the only place that can rewrite what the policy is about to read."
        ),
        HOOK_ON_BEFORE_ACTION: (
            "after the command is parsed, before it reaches the simulation. It can "
            "rewrite the command or refuse it and make the policy answer again."
        ),
        HOOK_ON_AFTER_FEEDBACK: (
            "after the simulation responds, before the next decision is prepared. It "
            "sees the outcome of the command that just ran, including the new list of "
            "commands on offer."
        ),
    },
    normalize_action_example=(
        '{"kind": "normalize_action", "action": "one command, e.g. take mug 1 from desk 1"}'
    ),
    context_shape=_ALFWORLD_CONTEXT_SHAPE,
    lifecycle_stages=(
        "An episode moves through recognisable stages — searching for the object, "
        "picking it up, transforming it if the task asks for that, and putting it "
        "where the task named. Naming the stage in `nb` and advancing it in "
        "`on_after_feedback` is usually what lets a later hook fire at one moment "
        "and stay quiet everywhere else. `ctx['observation']['phase']` distinguishes "
        "the coarse three, but not which places have already been searched: that is "
        "yours to track."
    ),
    boundary_rules=(
        "- It cannot see the grader. There is no expert walkthrough, no list of the "
        "places worth searching, no statement of which object satisfies the task. "
        "`ctx` holds only what the policy itself could see at that moment.",
        "- The task text is the whole of what is known about the goal, and parsing "
        "it -- for the object, the destination, whether it asks for heating or "
        "cleaning -- is fair game. What does not exist is any pre-resolved form of "
        "it.",
        "- Do not hard-code anything task-specific. A hook is run against rooms it "
        "has never seen: the same object is `mug 1` in one floor plan and absent "
        "from the next, and the number of drawers varies from three to seventeen.",
        "- Do not try to score the task. You improve how the policy attempts it; "
        "you do not decide whether it succeeded.",
    ),
    # No `submitted_line`: an ALFWorld episode ends when the task is completed,
    # so the rate would restate the `completed` count in the tally directly above.
    ignored_action_note="the simulation ignored this command",
    # Every phase's observation is worth the same, so there is nothing to weight.
    # What does need saying is that the whole thing runs several times the packet's
    # per-observation budget, and that the two halves fail differently when cut:
    # losing the room prose costs the editor the evidence that a search succeeded,
    # while losing the command list costs it the answer to "what would have worked
    # instead", which is the question every refused action raises. So the halves
    # are budgeted separately rather than one end being sacrificed.
    default_observation_share=1.0,
    essential_marker=COMMANDS_MARKER,
)


# -- DBBench -----------------------------------------------------------------

_DBBENCH_ENVIRONMENT = (
    "The policy answers a question by operating a SQL database, one action per "
    "turn. Two actions exist: `execute_sql[<SQL>]` runs one statement and returns "
    "the raw engine result, and `commit_final_answer[<JSON array>]` submits the "
    "answer and ends the episode. The opening observation lists table names and "
    "column headers only -- row data is not shown, so reading a value means "
    "querying it. Reward is a single bit.\n"
    "\n"
    "Two properties matter more than the rest. **A SELECT committed from the "
    "headers alone is a guess**, and nothing in the observation says whether the "
    "policy has looked; the only record of statements already tried is "
    "`ctx['history']['actions']`. And **INSERT/UPDATE/DELETE are graded on the "
    "table, not on the committed array**, so a policy that writes a correct SQL "
    "change and then forgets to run it, or commits without mutating, scores "
    "zero even if the array looks right."
)

_DBBENCH_CONTEXT_SHAPE = """```
ctx = {
  "hook": "<the hook point currently running>",
  "task": {"instruction_text": "<the question, verbatim>"},
  "action": None or {              # present for on_before_action / on_before_commit
    "raw": "execute_sql[SELECT ...]",
    "type": "execute_sql" or "commit_final_answer",
    "statement": "<the SQL, or None>",
    "answers": ["Vienna"] or None,  # only on commit
    "is_commit": True if this action submits the answer,
    "is_recognised": True if the engine will be asked to act on it,
  },
  "observation": {
    "text": "<schema, or the last SQL result>",
    "phase": "schema" | "result" | "committed",
    "tables": ["Football Teams", ...],
    "had_error": True if the last SQL was rejected,
    "row_count": <n or None>,
  },
  "history": {
    "turn": <turns so far>,
    "actions": ["execute_sql[...]", ...],
    "last_action": "<the previous action or None>",
    "action_types": {"execute_sql": n, "commit_final_answer": m},
    "phases": ["schema", "result", ...],
    "repeated_actions": <count of actions issued more than once>,
    "unrecognised_actions": <count the engine ignored>,
    "unrecognised_streak": <consecutive ignored actions>,
    "blocked_actions": <count this harness has blocked>,
    "stall_streak": <consecutive steps whose observation did not change>,
  },
  "budget": {"max_steps": n, "steps_used": n, "steps_left": n,
             "max_blocks": n, "blocks_used": n, "blocks_left": n},
  "harness_state": {"fired": {...}, "effects": {...}, "failures": {...}},
  "params": {<the harness parameters listed above>},
}

nb = {}   # a plain dict, shared by every hook within one episode and empty at
          # its start. Mutate it to remember something across turns.
```"""

DBBENCH = EditorProfile(
    benchmark="dbbench",
    agent="a SQL database agent",
    objective="answer database questions more often",
    environment_heading="The database",
    environment=_DBBENCH_ENVIRONMENT,
    hook_timing={
        HOOK_ON_EPISODE_START: (
            "once, before the first decision. Whatever it injects is folded into the "
            "system message and stays visible for the whole episode."
        ),
        HOOK_ON_BEFORE_DECISION: (
            "before every sampled action, after the previous observation is in hand. "
            "This is the only place that can rewrite what the policy is about to read."
        ),
        HOOK_ON_BEFORE_ACTION: (
            "after the action is parsed, before it reaches the database. It can "
            "rewrite the action or refuse it and make the policy answer again."
        ),
        HOOK_ON_AFTER_FEEDBACK: (
            "after the engine responds, before the next decision is prepared. It "
            "sees the outcome of the statement that just ran, including errors."
        ),
        HOOK_ON_BEFORE_COMMIT: (
            "only for `commit_final_answer`, the irreversible action that ends the "
            "episode and submits the answer. It runs after on_before_action."
        ),
    },
    normalize_action_example=(
        '{"kind": "normalize_action", "action": "execute_sql[SELECT ...] or '
        'commit_final_answer[\\"...\\"]"}'
    ),
    context_shape=_DBBENCH_CONTEXT_SHAPE,
    lifecycle_stages=(
        "An episode moves through recognisable stages — reading the schema, "
        "inspecting columns, writing the answer query or the mutation, and "
        "committing. Naming the stage in `nb` and advancing it in "
        "`on_after_feedback` is usually what lets a later hook fire at one "
        "moment and stay quiet everywhere else. `ctx['observation']['phase']` "
        "distinguishes schema / result / committed, but not which statements "
        "have already been tried: that is yours to track."
    ),
    boundary_rules=(
        "- It cannot see the grader. There is no gold SQL, no label, no table "
        "hash. `ctx` holds only what the policy itself could see at that moment.",
        "- The question text is the whole of what is known about the goal, and "
        "parsing it -- for the columns it names, whether it asks to insert or "
        "to look up -- is fair game. What does not exist is any pre-resolved form "
        "of it, and the table body is not in the opening observation.",
        "- Do not hard-code anything task-specific. A hook is run against tables "
        "it has never seen: the same column name means something else on the next "
        "task, and a value that appears in the evidence is not an answer to copy.",
        "- Do not try to score the answer. You improve how the policy attempts "
        "the task; you do not decide whether it succeeded.",
    ),
    submitted_line="submitted a final answer",
    ignored_action_note="the database ignored this action",
    observation_noun="result",
    observation_shares={
        "schema": 0.5,
        "result": 1.0,
        "committed": 0.0,
    },
)


PROFILES: dict[str, EditorProfile] = {
    WEBSHOP.benchmark: WEBSHOP,
    ALFWORLD.benchmark: ALFWORLD,
    DBBENCH.benchmark: DBBENCH,
}


def editor_profile(benchmark: str) -> EditorProfile:
    if benchmark not in PROFILES:
        raise ValueError(
            f"no editor prompt for benchmark {benchmark!r}; have {sorted(PROFILES)}"
        )
    return PROFILES[benchmark]


__all__ = ["ALFWORLD", "DBBENCH", "PROFILES", "WEBSHOP", "EditorProfile", "editor_profile"]

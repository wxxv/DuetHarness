"""WebShop's half of the episode: the `search[...]` / `click[...]` language.

Everything here was previously inlined in `duet/rollout/episode.py`. It is
unchanged in behaviour -- the action grammar, the parsing rule, the admissibility
mirror and every string shown to the policy are byte-for-byte what they were --
so the golden WebShop snapshot still pins it.

This module belongs to the training env, not the WebShop service env: unlike
`types.py` it is free to import from `duet.harness` and `duet.rollout`.
"""

from __future__ import annotations

import re
from typing import Any, Mapping, Sequence

from duet.envs.webshop.types import PAGE_DONE, PAGE_ITEM, Page
from duet.harness.hooks import HOOK_NAMES
from duet.rollout.adapter import fit_text
from duet.rollout.trajectory import END_PURCHASED

#: The action grammar is environment API documentation, not harness policy, so it
#: is not editable. Without it the policy cannot interact at all, and every
#: `delete_hook` ablation would collapse to zero reward for a reason that has
#: nothing to do with the hook being deleted. Everything advisory -- when to
#: search, what to check before buying, how to recover -- belongs to the harness.
ACTION_PROTOCOL = (
    "You are shopping in a text-based web store to satisfy a customer instruction.\n"
    "Each turn, reply with exactly one action and nothing else. Two actions exist:\n"
    "  search[query]        -- only on the search page\n"
    "  click[button text]   -- the text must match one of the listed buttons exactly\n"
    "\n"
    "How the store works:\n"
    "* Only the search page has a search bar. From a results page or a product page,\n"
    "  `search[...]` does nothing at all -- click `Back to Search` first, then search.\n"
    "* On a results page, each product is clicked by its id (the code like B01ABCDEFG),\n"
    "  not by its name.\n"
    "* `Buy Now` exists only on a product page, and clicking it ends the episode and\n"
    "  submits that product.\n"
    "An action naming a button that is not on the current page is ignored: the page\n"
    "does not change, and the attempt still costs you one of your actions."
)

_ACTION_RE = re.compile(r"(search|click)\s*\[([^\]]*)\]", re.IGNORECASE)


def split_action(action: str) -> tuple[bool, str | None, str | None]:
    match = _ACTION_RE.search(action)
    if match is None:
        return False, None, None
    return True, match.group(1).lower(), match.group(2).strip()


def parse_action(raw_response: str) -> str | None:
    """Pull a single canonical action out of a model response.

    Models wrap actions in prose, code fences and trailing explanations. Taking
    the last match rather than the first is deliberate: when a response reasons
    aloud about several candidate actions, the final one is the decision.
    """
    matches = list(_ACTION_RE.finditer(raw_response or ""))
    if not matches:
        return None
    match = matches[-1]
    kind = match.group(1).lower()
    argument = " ".join(match.group(2).split())
    if not argument:
        return None
    return f"{kind}[{argument}]"


def action_type(action: str | None) -> str | None:
    if not action:
        return None
    _, kind, _ = split_action(action)
    return kind


def is_commit(action: str) -> bool:
    _, kind, argument = split_action(action)
    return kind == "click" and (argument or "").strip().lower() == "buy now"


def looks_available(action: str, page: Page | None) -> bool:
    """Mirror of the env's admissibility rule, for the hook's benefit."""
    if page is None:
        return False
    _, kind, argument = split_action(action)
    if kind == "search":
        return page.has_search_bar and bool(argument)
    if kind == "click":
        lowered = (argument or "").lower()
        return lowered != "search" and lowered in set(page.clickables)
    return False


class WebShopAdapter:
    """Binds the state machine to WebShop's two-action grammar."""

    name = "webshop"
    action_protocol = ACTION_PROTOCOL
    hook_names = HOOK_NAMES
    unparseable_message = (
        "That was not a valid action. Reply with exactly one action, "
        "either search[query] or click[button text]."
    )
    terminal_end_reason = END_PURCHASED
    #: WebShop's verifier scores type, attributes, options and price separately,
    #: so a purchase can score anything in [0, 1].
    binary_reward = False
    signal_counters = ("searches", "clicks")
    signal_flags = ("reached_item_page",)

    def instruction_line(self, instruction_text: str) -> str:
        return f"Customer instruction: {instruction_text}"

    def observation_of(self, payload: Any) -> Page:
        return payload.page

    def parse_action(self, raw_response: str) -> str | None:
        return parse_action(raw_response)

    def action_type(self, action: str | None) -> str | None:
        return action_type(action)

    def is_commit(self, action: str) -> bool:
        return is_commit(action)

    def is_admissible(self, action: str, observation: Page | None) -> bool:
        return looks_available(action, observation)

    def action_context(self, action: str, observation: Page | None) -> dict[str, Any]:
        _, _, argument = split_action(action)
        return {
            "raw": action,
            "type": action_type(action),
            "arg": argument,
            "is_commit": is_commit(action),
            "is_recognised": looks_available(action, observation),
        }

    def observation_text(self, observation: Page | None, *, max_chars: int | None = None) -> str:
        text = observation.observation if observation is not None else ""
        return fit_text(text, max_chars)

    def observation_kind(self, observation: Page | None) -> str:
        return observation.page_type if observation is not None else ""

    def observation_context(self, observation: Page) -> dict[str, Any]:
        return {
            "text": observation.observation,
            "page_type": observation.page_type,
            "clickables": list(observation.clickables),
            "has_search_bar": observation.has_search_bar,
        }

    def history_context(self, kinds: Sequence[str]) -> Mapping[str, Any]:
        return {"page_types": list(kinds)}

    def trajectory_signals(self, turns: Sequence[Any]) -> Mapping[str, Any]:
        # These keys and values are what every report under `runs/` was written
        # with, and what the editor was shown during the WebShop experiment, so
        # they are reproduced exactly rather than tidied.
        return {
            "searches": sum(1 for turn in turns if turn.action_type == "search"),
            "clicks": sum(1 for turn in turns if turn.action_type == "click"),
            "pages_visited": sorted({turn.page_type for turn in turns if turn.page_type}),
            "reached_item_page": any(turn.page_type == PAGE_ITEM for turn in turns),
        }

    def is_terminal(self, observation: Page | None) -> bool:
        # A recognised buy that did not end the episode should be impossible;
        # treating a `done` page as terminal anyway stops a runtime surprise from
        # spinning the loop.
        return observation is not None and observation.page_type == PAGE_DONE

    def is_success(self, reward: float) -> bool:
        return reward >= 1.0


__all__ = [
    "ACTION_PROTOCOL",
    "WebShopAdapter",
    "action_type",
    "is_commit",
    "looks_available",
    "parse_action",
    "split_action",
]

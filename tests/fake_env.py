"""A miniature WebShop that obeys the env service's wire contract.

The real backend costs 62s and 14GB to boot, which makes it useless for testing
the episode state machine. This stand-in reproduces the parts of WebShop the
harness actually reacts to: a search page, results, a product page with
selectable options, and a Buy Now that scores the selection. Crucially it
reproduces the *behaviours* the hooks exist to handle -- silently ignoring an
unavailable action, and returning an unchanged page when the policy loops.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from duet.envs.webshop.adapter import WebShopAdapter
from duet.envs.webshop.types import (
    PAGE_DONE,
    PAGE_INDEX,
    PAGE_ITEM,
    PAGE_SEARCH_RESULTS,
    Page,
    SessionHandle,
    StepOutcome,
)

PRODUCTS = {
    "b09abcd001": {
        "name": "LITA small end table, coated steel frame, easy assemble",
        "price": 64.99,
        "options": ["blue", "black"],
        "attributes": ["easy assemble", "coated steel"],
    },
    "b09abcd002": {
        "name": "Generic wooden end table with drawer, oak finish, ships flat packed",
        "price": 120.0,
        "options": ["oak"],
        "attributes": [],
    },
    "b09abcd003": {
        "name": "Round accent side table, tempered glass top, chrome legs, indoor use only",
        "price": 45.5,
        "options": ["clear"],
        "attributes": [],
    },
}

#: The gold target the fake verifier scores against. Lives here, in the fake
#: *environment*, exactly as it lives inside the real env service -- never on the
#: episode side of the wire.
GOLD = {
    "asin": "b09abcd001",
    "attributes": ["easy assemble", "coated steel"],
    "options": ["blue"],
    "price_upper": 80.0,
}


@dataclass
class _Session:
    goal_index: int
    page_type: str = PAGE_INDEX
    asin: str | None = None
    selected: list[str] = field(default_factory=list)
    done: bool = False
    steps: int = 0


class FakeWebShopEnv:
    """Implements the `EnvHandle` protocol the episode depends on."""

    #: Same binding the real client carries, so the episode resolves the action
    #: language identically here.
    adapter = WebShopAdapter()

    def __init__(self, instruction_text: str | None = None) -> None:
        self.instruction_text = instruction_text or (
            "i need a small end table that is easy to assemble; pick a blue-coated "
            "steel frame that won't rust, and price lower than 80.00 dollars"
        )
        self.sessions: dict[str, _Session] = {}
        self.closed: list[str] = []
        self.actions: list[str] = []
        self._next_id = 0

    async def open_session(self, goal_index: int) -> SessionHandle:
        self._next_id += 1
        session_id = f"fake-{self._next_id}"
        self.sessions[session_id] = _Session(goal_index=goal_index)
        return SessionHandle(
            session_id=session_id,
            goal_index=goal_index,
            instruction_text=self.instruction_text,
            page=self._page(self.sessions[session_id]),
        )

    async def step(self, session_id: str, action: str) -> StepOutcome:
        session = self.sessions[session_id]
        if session.done:
            raise ValueError("session already finished")
        self.actions.append(action)
        session.steps += 1

        page_before = self._page(session)
        recognised = _recognised(action, page_before)
        reward = 0.0
        info: dict[str, Any] = {}

        if recognised:
            kind, argument = _split(action)
            if kind == "search":
                session.page_type = PAGE_SEARCH_RESULTS
                session.asin = None
                session.selected = []
            elif argument in PRODUCTS:
                session.page_type = PAGE_ITEM
                session.asin = argument
                session.selected = []
            elif argument == "back to search":
                session.page_type = PAGE_INDEX
                session.asin = None
                session.selected = []
            elif argument == "buy now":
                reward, info = _score(session)
                session.page_type = PAGE_DONE
                session.done = True
            elif session.asin and argument in PRODUCTS[session.asin]["options"]:
                session.selected = [argument]

        page = self._page(session)
        if session.done:
            info["env_steps"] = session.steps
        return StepOutcome(
            page=page,
            reward=reward,
            done=session.done,
            action_recognised=recognised,
            verbose_info=info,
        )

    async def close_session(self, session_id: str) -> None:
        self.closed.append(session_id)
        self.sessions.pop(session_id, None)

    def _page(self, session: _Session) -> Page:
        if session.page_type == PAGE_INDEX:
            return Page(
                observation=f"WebShop [SEP] Instruction: [SEP] {self.instruction_text} [SEP] Search",
                page_type=PAGE_INDEX,
                clickables=["search"],
                has_search_bar=True,
            )
        if session.page_type == PAGE_SEARCH_RESULTS:
            listing = " [SEP] ".join(
                f"{asin} [SEP] {item['name']} [SEP] ${item['price']}" for asin, item in PRODUCTS.items()
            )
            return Page(
                observation=f"Page 1 (Total results: {len(PRODUCTS)}) [SEP] Next > [SEP] {listing}",
                page_type=PAGE_SEARCH_RESULTS,
                clickables=["back to search", "next >", *PRODUCTS],
                has_search_bar=False,
            )
        if session.page_type == PAGE_ITEM:
            assert session.asin is not None
            item = PRODUCTS[session.asin]
            chosen = f" [SEP] You have selected {', '.join(session.selected)}" if session.selected else ""
            return Page(
                observation=(
                    f"{item['name']} [SEP] Price: ${item['price']} [SEP] "
                    f"color [SEP] {' [SEP] '.join(item['options'])}{chosen} [SEP] Buy Now"
                ),
                page_type=PAGE_ITEM,
                clickables=["back to search", "< prev", "description", "features", "buy now", *item["options"]],
                has_search_bar=False,
            )
        return Page(
            observation="Thank you for shopping with us!",
            page_type=PAGE_DONE,
            clickables=[],
            has_search_bar=False,
        )


def _split(action: str) -> tuple[str, str]:
    kind, _, rest = action.partition("[")
    return kind.strip().lower(), rest.rstrip("]").strip().lower()


def _recognised(action: str, page: Page) -> bool:
    kind, argument = _split(action)
    if kind == "search":
        return page.has_search_bar and bool(argument)
    if kind == "click":
        return argument != "search" and argument in set(page.clickables)
    return False


def _score(session: _Session) -> tuple[float, dict[str, Any]]:
    """A shaped reward in WebShop's spirit: partial credit per component."""
    if session.asin is None:
        return 0.0, {"r_type": 0.0, "r_att": 0.0, "r_option": 0.0, "r_price": 0.0}
    item = PRODUCTS[session.asin]
    r_type = 1.0 if session.asin == GOLD["asin"] else 0.0
    matched = len(set(item["attributes"]) & set(GOLD["attributes"]))
    r_att = matched / len(GOLD["attributes"])
    r_option = 1.0 if set(session.selected) >= set(GOLD["options"]) else 0.0
    r_price = 1.0 if item["price"] <= GOLD["price_upper"] else 0.0
    reward = r_type * r_att * r_option * r_price
    return reward, {
        "r_type": r_type,
        "r_att": r_att,
        "r_option": r_option,
        "r_price": r_price,
        "asin": session.asin,
    }

"""Wire format between the WebShop env service and the training loop.

Stdlib only, and shared verbatim by both conda envs, so the two halves cannot
drift apart. Deliberately plain dataclasses rather than pydantic models: the two
environments carry different pydantic majors.

The split of fields here *is* the information boundary. `Page` carries only what
the policy can see on screen; the gold target (asin, attributes, goal_options,
price_upper) never crosses this wire during an episode. `EpisodeOutcome` carries
the verifier's breakdown and is produced only once the episode is over, for the
isolated reward path.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

#: `SimServer.get_page_name` return values, plus our name for its empty string.
PAGE_INDEX = "index"
PAGE_SEARCH_RESULTS = "search_results"
PAGE_ITEM = "item_page"
PAGE_ITEM_SUB = "item_sub_page"
PAGE_DONE = "done"


@dataclass(frozen=True)
class Page:
    """Everything the policy can observe at one point in an episode."""

    observation: str
    page_type: str
    clickables: list[str]
    has_search_bar: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> Page:
        return cls(
            observation=payload["observation"],
            page_type=payload["page_type"],
            clickables=list(payload["clickables"]),
            has_search_bar=bool(payload["has_search_bar"]),
        )


@dataclass(frozen=True)
class SessionHandle:
    """A leased env slot, plus the opening page of the episode."""

    session_id: str
    goal_index: int
    instruction_text: str
    page: Page

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> SessionHandle:
        return cls(
            session_id=payload["session_id"],
            goal_index=int(payload["goal_index"]),
            instruction_text=payload["instruction_text"],
            page=Page.from_dict(payload["page"]),
        )


@dataclass(frozen=True)
class StepOutcome:
    """Result of one env.step.

    `reward` is non-zero only on the terminal buy-now step; WebShop gives no
    intermediate shaping. `verbose_info` is the verifier's per-component
    breakdown and is populated only when `done` is true.
    """

    page: Page
    reward: float
    done: bool
    action_recognised: bool
    verbose_info: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> StepOutcome:
        return cls(
            page=Page.from_dict(payload["page"]),
            reward=float(payload["reward"]),
            done=bool(payload["done"]),
            action_recognised=bool(payload["action_recognised"]),
            verbose_info=dict(payload.get("verbose_info") or {}),
        )

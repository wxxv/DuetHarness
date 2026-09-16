"""In-process WebShop backend: one SimServer, N leasable env slots.

Runs next to the patched WebShop checkout. Booting `SimServer` costs ~62s and
~14GB resident, so it is loaded exactly once and shared by every slot via
`WebAgentTextEnv(server=...)`.

Two upstream sharp edges are handled here rather than left to callers:

* `WebAgentTextEnv.reset(session=i)` keys `SimServer.user_sessions` by
  `str(i)`, so two concurrent episodes on the same goal would share one session
  dict. Each slot therefore carries a distinct `session_prefix`, which upstream
  prepends to the key while still passing the integer through as `session_int`
  for goal selection.
* `SimServer.assigned_instruction_text` is a single server-wide field that, when
  set, rewrites the instruction of *every* session. Nothing here sets it; a
  guard asserts it stays unset so a future upstream bump cannot silently
  contaminate concurrent episodes.
"""

from __future__ import annotations

import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Any

from duet.config import GOAL_SEED, WEBSHOP_REPO
from duet.envs.webshop.types import PAGE_INDEX, Page


def _ensure_webshop_importable() -> None:
    path = str(WEBSHOP_REPO)
    if path not in sys.path:
        sys.path.insert(0, path)


class SlotBusy(RuntimeError):
    """No env slot became free within the requested timeout."""


class UnknownSession(KeyError):
    """The session id is not currently leased."""


@dataclass
class _Slot:
    index: int
    env: Any
    lock: threading.Lock = field(default_factory=threading.Lock)
    session_id: str | None = None
    goal_index: int | None = None
    steps: int = 0
    done: bool = False
    #: Page as of the last observation, so action availability can be judged
    #: without re-parsing the HTML that `env.step` is about to parse anyway.
    page: Page | None = None
    #: Monotonic time of the last call that touched this lease. Reaping keys off
    #: activity rather than lease age so a slow episode is never mistaken for an
    #: abandoned one.
    last_active: float = 0.0


class WebShopBackend:
    """N concurrent WebShop episodes over one shared product catalogue.

    `num_slots` and `max_env_workers` are separate on purpose, and they end up at
    very different values. A slot is a lease held for the whole episode, and an
    episode spends nearly all of its wall time waiting on the policy rather than
    in the environment, so slots should be plentiful. The env work itself does not
    parallelise at all: measured on this host over 96 scripted episodes per level,
    serial throughput is 25-31 steps/s and every added thread makes it worse (0.44x
    at two threads, 0.30x at four), monotonically and independently of the order
    the levels are run in. The shared Lucene searcher and BeautifulSoup rendering
    contend rather than overlap, so the default is a single env worker; slots stay
    generous so episodes can still queue up while waiting on the policy.

    Reproduce the sweep with `python -m duet.scripts.bench_env_concurrency`.
    """

    def __init__(
        self,
        num_slots: int = 32,
        num_products: int | None = None,
        max_env_workers: int = 1,
        lease_ttl: float = 600.0,
    ) -> None:
        _ensure_webshop_importable()
        import random

        from web_agent_site.envs import WebAgentTextEnv

        # Product prices are drawn from the global RNG upstream of SimServer's own
        # `random.seed(233)`, and the frozen price_upper in goals.jsonl was
        # generated under this seed. Reseeding here keeps the live environment's
        # prices consistent with the frozen instructions.
        random.seed(GOAL_SEED)

        boot_start = time.time()
        root = WebAgentTextEnv(
            observation_mode="text",
            human_goals=True,
            num_products=num_products,
            session_prefix="s0-",
        )
        self.server = root.server
        self.boot_seconds = time.time() - boot_start

        self._slots: list[_Slot] = [_Slot(index=0, env=root)]
        for i in range(1, num_slots):
            env = WebAgentTextEnv(
                observation_mode="text",
                human_goals=True,
                server=self.server,
                session_prefix=f"s{i}-",
            )
            self._slots.append(_Slot(index=i, env=env))

        self._free: list[int] = list(range(num_slots))
        self._free_cv = threading.Condition()
        self._by_session: dict[str, _Slot] = {}
        self._registry_lock = threading.Lock()
        self._env_workers = threading.BoundedSemaphore(max(1, max_env_workers))
        self.max_env_workers = max(1, max_env_workers)
        self.lease_ttl = lease_ttl

        self.num_goals = len(self.server.goals)
        self.num_products = len(self.server.product_prices)
        self.episodes_started = 0
        self.episodes_finished = 0
        self.slots_reaped = 0

    # -- observation helpers -------------------------------------------------

    def _read_page(self, slot: _Slot) -> Page:
        env = slot.env
        actions = env.get_available_actions()
        raw_page = self.server.get_page_name(env.browser.current_url)
        return Page(
            observation=env.observation,
            page_type=raw_page if raw_page else PAGE_INDEX,
            clickables=list(actions["clickables"]),
            has_search_bar=bool(actions["has_search_bar"]),
        )

    def _assert_no_instruction_override(self) -> None:
        if self.server.assigned_instruction_text is not None:
            raise RuntimeError(
                "SimServer.assigned_instruction_text is set; it rewrites the "
                "instruction of every session and would cross-contaminate "
                "concurrent episodes"
            )

    # -- leasing -------------------------------------------------------------

    def _acquire(self, timeout: float) -> _Slot:
        deadline = time.monotonic() + timeout
        with self._free_cv:
            while not self._free:
                # Reaping here rather than on a timer: an abandoned lease only
                # matters once the pool is empty, and this is the one place that
                # observes that. Without it a client that times out mid-episode
                # strands its slot for the life of the process, and enough of
                # those starve the service permanently.
                if self._reap_expired():
                    continue
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise SlotBusy(f"no free env slot after {timeout:.1f}s")
                self._free_cv.wait(remaining)
            return self._slots[self._free.pop()]

    def _reap_expired(self) -> int:
        """Reclaim leases that have been silent for longer than `lease_ttl`.

        Called with `_free_cv` held. A slot mid-`step` holds its own lock, so a
        busy one is skipped rather than pulled out from under its caller.
        """
        now = time.monotonic()
        with self._registry_lock:
            stale = [
                (session_id, slot)
                for session_id, slot in self._by_session.items()
                if now - slot.last_active > self.lease_ttl
            ]
            for session_id, _ in stale:
                del self._by_session[session_id]

        reclaimed = 0
        for session_id, slot in stale:
            if not slot.lock.acquire(blocking=False):
                with self._registry_lock:
                    self._by_session[session_id] = slot
                continue
            try:
                self._clear(slot, session_id)
            finally:
                slot.lock.release()
            self._free.append(slot.index)
            reclaimed += 1
            self.slots_reaped += 1
        return reclaimed

    def _clear(self, slot: _Slot, session_id: str) -> None:
        """Wipe episode state from a slot. The caller must hold `slot.lock`."""
        self.server.user_sessions.pop(session_id, None)
        slot.session_id = None
        slot.goal_index = None
        slot.done = False
        slot.steps = 0
        slot.page = None

    def _release(self, slot: _Slot) -> None:
        with self._free_cv:
            self._free.append(slot.index)
            self._free_cv.notify()

    def _slot_for(self, session_id: str) -> _Slot:
        with self._registry_lock:
            slot = self._by_session.get(session_id)
        if slot is None:
            raise UnknownSession(session_id)
        return slot

    # -- episode lifecycle ---------------------------------------------------

    def open_session(self, goal_index: int, timeout: float = 300.0) -> dict[str, Any]:
        if not 0 <= goal_index < self.num_goals:
            raise ValueError(f"goal_index {goal_index} outside [0, {self.num_goals})")
        self._assert_no_instruction_override()
        slot = self._acquire(timeout)
        try:
            with slot.lock, self._env_workers:
                # Drop any session dict this slot left behind on a previous
                # episode: upstream's reset path refreshes the page/keyword
                # fields but leaves `done` and `reward` from the last run.
                self.server.user_sessions.pop(f"s{slot.index}-{goal_index}", None)

                slot.env.reset(session=goal_index)
                slot.session_id = slot.env.session
                slot.goal_index = goal_index
                slot.steps = 0
                slot.done = False
                slot.page = self._read_page(slot)
                slot.last_active = time.monotonic()
                payload = {
                    "session_id": slot.session_id,
                    "goal_index": goal_index,
                    "instruction_text": _strip_template_label(slot.env.instruction_text),
                    "page": slot.page.to_dict(),
                }
            with self._registry_lock:
                self._by_session[slot.session_id] = slot
            self.episodes_started += 1
            return payload
        except Exception:
            self._release(slot)
            raise

    def step(self, session_id: str, action: str) -> dict[str, Any]:
        slot = self._slot_for(session_id)
        with slot.lock, self._env_workers:
            if slot.done:
                raise ValueError(f"session {session_id} already finished")
            assert slot.page is not None
            # Upstream silently no-ops on unparsable or unavailable actions,
            # returning reward 0 / done False, which is indistinguishable from a
            # legitimate step that changed nothing. Decide recognition against
            # the page we already hold so the harness can see the difference.
            recognised = action_is_recognised(action, slot.page)
            _, reward, done, _ = slot.env.step(action)
            slot.steps += 1
            slot.done = bool(done)
            slot.page = self._read_page(slot)
            slot.last_active = time.monotonic()
            info: dict[str, Any] = {}
            if done:
                session = self.server.user_sessions.get(session_id, {})
                info = _plain(session.get("verbose_info") or {})
                info["env_steps"] = slot.steps
            return {
                "page": slot.page.to_dict(),
                "reward": float(reward),
                "done": bool(done),
                "action_recognised": recognised,
                "verbose_info": info,
            }

    def close_session(self, session_id: str) -> dict[str, Any]:
        slot = self._slot_for(session_id)
        with self._registry_lock:
            self._by_session.pop(session_id, None)
        with slot.lock:
            steps = slot.steps
            self._clear(slot, session_id)
        self._release(slot)
        self.episodes_finished += 1
        return {"closed": session_id, "env_steps": steps}

    # -- introspection -------------------------------------------------------

    def health(self) -> dict[str, Any]:
        with self._free_cv:
            free = len(self._free)
        return {
            "ready": True,
            "num_slots": len(self._slots),
            "max_env_workers": self.max_env_workers,
            "slots_free": free,
            "num_goals": self.num_goals,
            "num_products": self.num_products,
            "boot_seconds": round(self.boot_seconds, 1),
            "episodes_started": self.episodes_started,
            "episodes_finished": self.episodes_finished,
            "slots_reaped": self.slots_reaped,
            "search_seconds": round(self.server.search_time, 1),
            "render_seconds": round(self.server.render_time, 1),
        }


#: `search_page.html` renders `<h4>Instruction: <br>{{ instruction_text }}</h4>`,
#: and upstream reads the instruction back by scraping that heading, so the label
#: comes along with it. Stripping it here is what makes the live instruction match
#: the frozen split -- without it every episode is scored against a task whose
#: recorded text differs from the one the policy was shown.
_INSTRUCTION_LABEL = "Instruction:"


def _strip_template_label(text: str) -> str:
    cleaned = (text or "").strip()
    if cleaned.startswith(_INSTRUCTION_LABEL):
        cleaned = cleaned[len(_INSTRUCTION_LABEL) :]
    return cleaned.strip()


def action_is_recognised(action: str, page: Page) -> bool:
    """Whether WebShop will act on this action string, mirroring `env.step`.

    `env.step` lowercases the argument and looks it up in the clickable map,
    whose keys come from button text (already lowercased) and radio option
    values (not lowercased). The asymmetry is upstream behaviour, so match it
    exactly rather than lowercasing both sides.
    """
    _ensure_webshop_importable()
    from web_agent_site.engine.engine import parse_action

    name, arg = parse_action(action)
    if arg is not None:
        arg = arg.lower()
    if name == "search":
        return page.has_search_bar and bool(arg and arg.strip())
    if name == "click":
        return arg is not None and arg != "search" and arg in set(page.clickables)
    return False


def _plain(value: Any) -> Any:
    """Coerce the verifier's info dict into something JSON-serialisable."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_plain(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)

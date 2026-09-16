"""In-process ALFWorld backend: N leasable slots over one serialised TextWorld.

The shape here is dictated by a measurement, not by symmetry with WebShop. Two
findings decide everything (reproduce with
`scripts/measure_alfworld_concurrency.py`):

* **TextWorld cannot be called concurrently at all.** Its PDDL layer keeps a
  module-level parser (`_PARSER` in `textworld/envs/pddl/textgen`), so two threads
  corrupt its rule stack and the process dies with `IndexError: pop from empty
  list` -- during game loading *and* during stepping an already-loaded game, at
  two threads, reproducibly. So the lock below is unconditional and is not a
  tunable: unlike WebShop, where added env workers merely made things slower, here
  they are a correctness failure. Throughput past one process comes from replicas,
  which the client already supports through `DUET_ALFWORLD_SERVICE_URLS`.
* **There is nothing expensive to share.** WebShop pre-builds its slots around one
  62s/14GB catalogue; an ALFWorld slot has no such anchor, because each episode
  loads its own game. Loading costs ~0.8s and stepping ~7-66ms depending on the
  action, so a slot holds an env only for the life of an episode and drops it at
  the end rather than being pooled.

A slot is therefore a *lease*, bounding how many games are resident at once, and
it is generous for the same reason as WebShop's: an episode spends nearly all its
wall time waiting on the policy, not in the environment.
"""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from duet.envs.alfworld.tasks import all_games
from duet.envs.alfworld.types import Observation

#: Step ceiling handed to TextWorld. Only a backstop: TextWorld raises `done` both
#: on a win and on exhausting this, so it is kept far above any harness budget
#: (ALFWorld's `max_steps` maxes at 50) to keep `done` meaning "the game ended".
#: Without the gap, an episode that merely ran out of steps would be recorded as
#: having completed, with reward 0.
GAME_STEP_CEILING = 400


class SlotBusy(RuntimeError):
    """No env slot became free within the requested timeout."""


class UnknownSession(KeyError):
    """The session id is not currently leased."""


@dataclass
class _Slot:
    index: int
    #: The live TextWorld env, or None between episodes. Unlike WebShop's slots,
    #: this is built per episode and released with the lease.
    env: Any = None
    lock: threading.Lock = field(default_factory=threading.Lock)
    session_id: str | None = None
    goal_index: int | None = None
    steps: int = 0
    done: bool = False
    #: Observation as of the last call, so admissibility is judged against the
    #: list the policy was actually shown rather than re-derived after the step.
    observation: Observation | None = None
    last_active: float = 0.0


class ALFWorldBackend:
    """N concurrent ALFWorld episodes, with every env call serialised."""

    def __init__(self, num_slots: int = 16, lease_ttl: float = 600.0) -> None:
        boot_start = time.time()
        self._games = all_games()
        self._slots = [_Slot(index=i) for i in range(num_slots)]
        self._free: list[int] = list(range(num_slots))
        self._free_cv = threading.Condition()
        self._by_session: dict[str, _Slot] = {}
        self._registry_lock = threading.Lock()
        #: Every TextWorld call in this process goes through here. See the module
        #: docstring: this is a correctness requirement, not a throughput knob.
        self._textworld = threading.Lock()
        self.lease_ttl = lease_ttl
        self.boot_seconds = time.time() - boot_start

        self.num_games = len(self._games)
        self.episodes_started = 0
        self.episodes_finished = 0
        self.slots_reaped = 0
        #: Time inside the TextWorld lock, and time spent waiting to get in. Kept
        #: apart because they say opposite things: work is what a replica costs,
        #: while waiting is what a second replica would remove. Summed across
        #: concurrent callers, so `env_wait_seconds` can exceed wall clock -- that
        #: it does is the finding, not an error.
        self.env_seconds = 0.0
        self.env_wait_seconds = 0.0

    # -- env plumbing --------------------------------------------------------

    def _make_env(self, game_file: str) -> Any:
        """One game, wrapped the way `AlfredTWEnv` wraps it.

        `expert_plan` is deliberately absent from `request_infos`: upstream adds it
        only under `training_method='dagger'`, and it is the expert's next action --
        gold, and exactly what must not be reachable from a rollout.
        """
        import textworld
        import textworld.gym
        from alfworld.agents.environment.alfred_tw_env import (
            AlfredDemangler,
            AlfredInfos,
        )

        from duet.config import ALFWORLD_DATA_ROOT

        request_infos = textworld.EnvInfos(
            won=True, admissible_commands=True, extras=["gamefile"]
        )
        env_id = textworld.gym.register_games(
            [str(ALFWORLD_DATA_ROOT / game_file)],
            request_infos,
            batch_size=1,
            asynchronous=False,
            max_episode_steps=GAME_STEP_CEILING,
            wrappers=[AlfredDemangler(shuffle=False), AlfredInfos],
        )
        return textworld.gym.make(env_id)

    @staticmethod
    def _observe(text: str, infos: dict[str, Any]) -> Observation:
        return Observation(text=text, admissible=list(infos["admissible_commands"][0]))

    @staticmethod
    def _first_observation(text: str, task_text: str) -> str:
        """The opening room description, without TextWorld's framing.

        The raw first observation is three paragraphs: a `-= Welcome to TextWorld,
        ALFRED! =-` banner, the room description, and the task restated. The
        episode already renders the task as its own line, so leaving the third
        paragraph in shows it to the policy twice; the banner says nothing at all.
        The standard ALFWorld agent drops the banner for the same reason.

        Both cuts are conditional on recognising what is being cut, so a game whose
        opening has a different shape is passed through untouched rather than
        losing its room description to an assumption about paragraph counts.
        """
        paragraphs = [p for p in (text or "").split("\n\n") if p.strip()]
        if paragraphs and paragraphs[0].strip().startswith("-="):
            paragraphs = paragraphs[1:]
        if len(paragraphs) > 1 and paragraphs[-1].strip() == task_text.strip():
            paragraphs = paragraphs[:-1]
        return "\n\n".join(paragraphs).strip() or (text or "").strip()

    # -- leasing -------------------------------------------------------------

    def _acquire(self, timeout: float) -> _Slot:
        deadline = time.monotonic() + timeout
        with self._free_cv:
            while not self._free:
                # Reaped here rather than on a timer, for the reason WebShop's
                # backend gives: an abandoned lease only matters once the pool is
                # empty, and this is the one place that observes it. It matters
                # more here, because a stranded lease also holds a live game.
                if self._reap_expired():
                    continue
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise SlotBusy(f"no free env slot after {timeout:.1f}s")
                self._free_cv.wait(remaining)
            return self._slots[self._free.pop()]

    def _reap_expired(self) -> int:
        """Reclaim leases silent for longer than `lease_ttl`. Called with the cv held."""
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
        for _session_id, slot in stale:
            if not slot.lock.acquire(blocking=False):
                with self._registry_lock:
                    self._by_session[_session_id] = slot
                continue
            try:
                self._clear(slot)
            finally:
                slot.lock.release()
            self._free.append(slot.index)
            reclaimed += 1
            self.slots_reaped += 1
        return reclaimed

    def _clear(self, slot: _Slot) -> None:
        """Drop the episode and its game. The caller must hold `slot.lock`."""
        if slot.env is not None:
            with self._textworld:
                try:
                    slot.env.close()
                except Exception:
                    # A game that fails to close must not strand the slot; the
                    # lease is what the pool accounts for, not the env object.
                    pass
            slot.env = None
        slot.session_id = None
        slot.goal_index = None
        slot.done = False
        slot.steps = 0
        slot.observation = None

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
        record = self._games.get(int(goal_index))
        if record is None:
            raise ValueError(f"unknown goal_index {goal_index}; {self.num_games} games are frozen")

        slot = self._acquire(timeout)
        try:
            session_id = f"aw-{slot.index}-{uuid.uuid4().hex[:12]}"
            with slot.lock:
                queued = time.perf_counter()
                with self._textworld:
                    started = time.perf_counter()
                    slot.env = self._make_env(record["game_file"])
                    text, infos = slot.env.reset()
                    self.env_seconds += time.perf_counter() - started
                self.env_wait_seconds += started - queued

                slot.session_id = session_id
                slot.goal_index = int(goal_index)
                slot.steps = 0
                slot.done = False
                slot.observation = self._observe(
                    self._first_observation(text[0], record["task_text"]), infos
                )
                slot.last_active = time.monotonic()
                payload = {
                    "session_id": session_id,
                    "goal_index": int(goal_index),
                    # The frozen text, not the game's, so the episode is scored
                    # against the same string the split recorded. They agree today
                    # -- `scripts/verify_alfworld_data.py` checks that -- and this
                    # keeps them agreeing if a re-download ever shifts the game.
                    "instruction_text": record["task_text"],
                    "observation": slot.observation.to_dict(),
                }
            with self._registry_lock:
                self._by_session[session_id] = slot
            self.episodes_started += 1
            return payload
        except Exception:
            with slot.lock:
                self._clear(slot)
            self._release(slot)
            raise

    def step(self, session_id: str, action: str) -> dict[str, Any]:
        slot = self._slot_for(session_id)
        with slot.lock:
            if slot.done:
                raise ValueError(f"session {session_id} already finished")
            if slot.env is None or slot.observation is None:
                raise UnknownSession(session_id)

            # Decided against the list the policy was shown, before the step
            # replaces it. The game's own refusal is the bare string "Nothing
            # happens.", which a legitimate observation could also produce, so
            # matching on text would be both fragile and wrong.
            recognised = action in slot.observation.admissible

            queued = time.perf_counter()
            with self._textworld:
                started = time.perf_counter()
                text, _score, done, infos = slot.env.step([action])
                self.env_seconds += time.perf_counter() - started
            self.env_wait_seconds += started - queued

            slot.steps += 1
            slot.observation = self._observe(text[0], infos)
            slot.done = bool(done[0])
            slot.last_active = time.monotonic()

            # ALFWorld scores binary success, so the reward is `won` rather than
            # TextWorld's score. A `done` without `won` means the game hit
            # `GAME_STEP_CEILING`, which the harness budget is kept well below.
            won = bool(infos["won"][0])
            info: dict[str, Any] = {}
            if slot.done:
                info = {"won": won, "env_steps": slot.steps}
            return {
                "observation": slot.observation.to_dict(),
                "reward": 1.0 if won else 0.0,
                "done": slot.done,
                "action_recognised": recognised,
                "verbose_info": info,
            }

    def close_session(self, session_id: str) -> dict[str, Any]:
        slot = self._slot_for(session_id)
        with self._registry_lock:
            self._by_session.pop(session_id, None)
        with slot.lock:
            steps = slot.steps
            self._clear(slot)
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
            # Named as WebShop's health names it so dashboards need no special
            # case, and fixed at one because more is unsafe rather than slow.
            "max_env_workers": 1,
            "slots_free": free,
            "num_games": self.num_games,
            "boot_seconds": round(self.boot_seconds, 1),
            "episodes_started": self.episodes_started,
            "episodes_finished": self.episodes_finished,
            "slots_reaped": self.slots_reaped,
            "env_seconds": round(self.env_seconds, 1),
            "env_wait_seconds": round(self.env_wait_seconds, 1),
        }


__all__ = ["GAME_STEP_CEILING", "ALFWorldBackend", "SlotBusy", "UnknownSession"]

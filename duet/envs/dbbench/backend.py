"""In-process DBBench backend: N leasable slots over one shared SQL engine.

Unlike WebShop there is nothing expensive to share -- each episode builds its
own schema from the frozen record -- so a slot is a lease, not a pooled env.
SQLite connections are per-slot and cheap; MySQL creates a disposable schema
on the shared server and drops it when the lease ends.

Gold SQL and labels stay in this process. The wire carries the schema, the
result of SQL the policy itself ran, and a terminal verifier payload.
"""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from duet.envs.dbbench.adapter import commit_answers, is_commit, sql_of
from duet.envs.dbbench.database import EpisodeDB, apply_gold_sql, open_episode_db
from duet.envs.dbbench.schema import (
    MUTATIONS,
    compare_results,
    gold_label,
    gold_sql,
    operation_family,
    render_schema,
    table_names,
)
from duet.envs.dbbench.tasks import all_tasks
from duet.envs.dbbench.types import (
    PHASE_COMMITTED,
    PHASE_RESULT,
    PHASE_SCHEMA,
    Observation,
)


class SlotBusy(RuntimeError):
    """No env slot became free within the requested timeout."""


class UnknownSession(KeyError):
    """The session id is not currently leased."""


@dataclass
class _Slot:
    index: int
    db: EpisodeDB | None = None
    record: dict[str, Any] | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)
    session_id: str | None = None
    goal_index: int | None = None
    steps: int = 0
    done: bool = False
    observation: Observation | None = None
    last_active: float = 0.0


class DBBenchBackend:
    """N concurrent DBBench episodes over one SQL engine."""

    def __init__(
        self,
        num_slots: int = 32,
        lease_ttl: float = 600.0,
        engine: str = "sqlite",
    ) -> None:
        boot_start = time.time()
        self._tasks = all_tasks()
        self.engine = engine
        self._slots = [_Slot(index=i) for i in range(num_slots)]
        self._free: list[int] = list(range(num_slots))
        self._free_cv = threading.Condition()
        self._by_session: dict[str, _Slot] = {}
        self._registry_lock = threading.Lock()
        self.lease_ttl = lease_ttl
        self.boot_seconds = time.time() - boot_start
        self.num_tasks = len(self._tasks)
        self.episodes_started = 0
        self.episodes_finished = 0
        self.slots_reaped = 0
        self.env_seconds = 0.0
        self.env_wait_seconds = 0.0

    def _acquire(self, timeout: float) -> _Slot:
        deadline = time.monotonic() + timeout
        with self._free_cv:
            while not self._free:
                if self._reap_expired():
                    continue
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise SlotBusy(f"no free env slot after {timeout:.1f}s")
                self._free_cv.wait(remaining)
            return self._slots[self._free.pop()]

    def _reap_expired(self) -> int:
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
        if slot.db is not None:
            try:
                slot.db.close()
            except Exception:
                pass
            slot.db = None
        slot.record = None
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

    def _schema_observation(self, record: dict[str, Any]) -> Observation:
        return Observation(
            text=render_schema(record),
            phase=PHASE_SCHEMA,
            tables=table_names(record),
            had_error=False,
            row_count=None,
        )

    def open_session(self, goal_index: int, timeout: float = 300.0) -> dict[str, Any]:
        record = self._tasks.get(int(goal_index))
        if record is None:
            raise ValueError(f"unknown goal_index {goal_index}; {self.num_tasks} tasks are frozen")

        slot = self._acquire(timeout)
        try:
            session_id = f"db-{slot.index}-{uuid.uuid4().hex[:12]}"
            with slot.lock:
                queued = time.perf_counter()
                started = time.perf_counter()
                db = open_episode_db(self.engine, f"dbbench_{session_id.replace('-', '_')}")
                db.load(record)
                self.env_seconds += time.perf_counter() - started
                self.env_wait_seconds += started - queued
                slot.db = db
                slot.record = record
                slot.session_id = session_id
                slot.goal_index = int(goal_index)
                slot.steps = 0
                slot.done = False
                slot.observation = self._schema_observation(record)
                slot.last_active = time.monotonic()
                payload = {
                    "session_id": session_id,
                    "goal_index": int(goal_index),
                    "instruction_text": record.get("instruction_text") or record.get("description") or "",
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
            if slot.db is None or slot.record is None or slot.observation is None:
                raise UnknownSession(session_id)

            queued = time.perf_counter()
            started = time.perf_counter()
            if is_commit(action):
                outcome = self._commit(slot, action)
            else:
                statement = sql_of(action)
                if not statement:
                    outcome = {
                        "observation": slot.observation.to_dict(),
                        "reward": 0.0,
                        "done": False,
                        "action_recognised": False,
                        "verbose_info": {},
                    }
                else:
                    result = slot.db.execute(statement)
                    slot.observation = Observation(
                        text=result.text,
                        phase=PHASE_RESULT,
                        tables=table_names(slot.record),
                        had_error=result.had_error,
                        row_count=result.row_count,
                    )
                    outcome = {
                        "observation": slot.observation.to_dict(),
                        "reward": 0.0,
                        "done": False,
                        "action_recognised": True,
                        "verbose_info": {},
                    }
            self.env_seconds += time.perf_counter() - started
            self.env_wait_seconds += started - queued
            slot.steps += 1
            slot.last_active = time.monotonic()
            if outcome["done"]:
                slot.done = True
            return outcome

    def _commit(self, slot: _Slot, action: str) -> dict[str, Any]:
        answers = commit_answers(action)
        record = slot.record or {}
        family = operation_family(record)
        submitted = answers
        gold: Any
        if family in MUTATIONS:
            assert slot.db is not None
            submitted = slot.db.hash_tables(record)
            gold = self._mutation_gold(record)
        else:
            gold = gold_label(record)
        correct = compare_results(submitted, gold, family)
        slot.observation = Observation(
            text="Answer submitted.",
            phase=PHASE_COMMITTED,
            tables=table_names(record),
            had_error=False,
            row_count=None,
        )
        return {
            "observation": slot.observation.to_dict(),
            "reward": 1.0 if correct else 0.0,
            "done": True,
            "action_recognised": True,
            "verbose_info": {
                "is_correct": correct,
                "family": family,
                "submitted": answers,
            },
        }

    def _mutation_gold(self, record: dict[str, Any]) -> str:
        """Hash of the table after the gold SQL, computed on a sibling copy.

        Official `answer_md5` is MySQL-specific and is the fallback when gold
        SQL is missing or fails on this engine -- not the first choice, so a
        SQLite collection still grades its own mutations consistently.
        """
        sql = gold_sql(record)
        if sql:
            sibling: EpisodeDB | None = None
            try:
                sibling = open_episode_db(self.engine, f"dbbench_gold_{uuid.uuid4().hex[:10]}")
                sibling.load(record)
                result = apply_gold_sql(sibling, record, sql)
                if not result.had_error:
                    return sibling.hash_tables(record)
            except Exception:
                pass
            finally:
                if sibling is not None:
                    sibling.close()
        raw = record.get("answer_md5") or ""
        return str(raw)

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

    def health(self) -> dict[str, Any]:
        with self._free_cv:
            free = len(self._free)
        return {
            "ready": True,
            "engine": self.engine,
            "num_slots": len(self._slots),
            "max_env_workers": 1,
            "slots_free": free,
            "num_tasks": self.num_tasks,
            "boot_seconds": round(self.boot_seconds, 1),
            "episodes_started": self.episodes_started,
            "episodes_finished": self.episodes_finished,
            "slots_reaped": self.slots_reaped,
            "env_seconds": round(self.env_seconds, 1),
            "env_wait_seconds": round(self.env_wait_seconds, 1),
        }


__all__ = ["DBBenchBackend", "SlotBusy", "UnknownSession"]

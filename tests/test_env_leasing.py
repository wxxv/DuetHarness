"""Slot leasing rules, exercised without booting WebShop.

Leasing is pure bookkeeping over `_free` / `_by_session`, so these build a
backend with `__new__` and fill in only the leasing state. The alternative is the
62s / 14GB boot in `test_env_service_live.py`, which is far too expensive for the
one behaviour that matters here: a lease whose client disappears must come back.
"""

from __future__ import annotations

import threading
import time
import types

import pytest

from duet.envs.webshop.backend import SlotBusy, WebShopBackend, _Slot


def make_backend(num_slots: int = 2, lease_ttl: float = 600.0) -> WebShopBackend:
    backend = object.__new__(WebShopBackend)
    backend._slots = [_Slot(index=i, env=None) for i in range(num_slots)]
    backend._free = list(range(num_slots))
    backend._free_cv = threading.Condition()
    backend._by_session = {}
    backend._registry_lock = threading.Lock()
    backend.lease_ttl = lease_ttl
    backend.slots_reaped = 0
    backend.server = types.SimpleNamespace(user_sessions={})
    return backend


def lease(backend: WebShopBackend, session_id: str, *, idle: float = 0.0) -> _Slot:
    """Take a slot and register it as `session_id`, idle for `idle` seconds."""
    slot = backend._acquire(timeout=0.0)
    slot.session_id = session_id
    slot.last_active = time.monotonic() - idle
    backend._by_session[session_id] = slot
    backend.server.user_sessions[session_id] = {"goal": 1}
    return slot


def test_a_full_pool_refuses_a_new_lease():
    backend = make_backend(num_slots=1)
    lease(backend, "live")

    with pytest.raises(SlotBusy):
        backend._acquire(timeout=0.0)


def test_an_abandoned_lease_is_reclaimed_once_the_pool_runs_dry():
    # The failure this guards: a client that times out mid-episode never sends
    # its close, so before reaping the slot was stranded for the life of the
    # process and enough of those starved the service permanently.
    backend = make_backend(num_slots=1, lease_ttl=60.0)
    lease(backend, "abandoned", idle=120.0)

    slot = backend._acquire(timeout=0.0)

    assert slot.index == 0
    assert backend.slots_reaped == 1
    assert "abandoned" not in backend._by_session
    assert "abandoned" not in backend.server.user_sessions, "env state must be wiped too"


def test_a_slow_episode_keeps_its_lease():
    # Reaping keys off last activity, not lease age, so an episode that is merely
    # slow is never confused with one whose client went away.
    backend = make_backend(num_slots=1, lease_ttl=60.0)
    lease(backend, "slow", idle=30.0)

    with pytest.raises(SlotBusy):
        backend._acquire(timeout=0.0)

    assert backend.slots_reaped == 0
    assert "slow" in backend._by_session


def test_a_lease_busy_in_the_env_is_left_alone():
    # An expired lease whose slot is mid-step still holds its lock. Pulling it out
    # from under that caller would hand one env to two episodes.
    backend = make_backend(num_slots=1, lease_ttl=60.0)
    slot = lease(backend, "stepping", idle=120.0)

    slot.lock.acquire()
    try:
        with pytest.raises(SlotBusy):
            backend._acquire(timeout=0.0)
    finally:
        slot.lock.release()

    assert backend.slots_reaped == 0
    assert backend._by_session["stepping"] is slot, "the lease must survive to be reaped later"


def test_reaping_frees_every_expired_lease_at_once():
    backend = make_backend(num_slots=3, lease_ttl=60.0)
    lease(backend, "gone-a", idle=120.0)
    lease(backend, "gone-b", idle=120.0)
    lease(backend, "live", idle=1.0)

    backend._acquire(timeout=0.0)

    assert backend.slots_reaped == 2
    assert set(backend._by_session) == {"live"}

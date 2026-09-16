"""HTTP front for `WebShopBackend`.

Kept as a resident service for two reasons: the 62s / 14GB boot is paid once
across every experiment rather than once per run, and slot leasing gives the
loop natural backpressure instead of letting it open unbounded episodes.

Handlers are sync `def` so Starlette runs them on its thread pool, which is
what lets the N env slots actually overlap. Scaling past one process means
running several of these on different ports and pointing the client at all of
them -- the catalogue cannot be shared across processes.
"""

from __future__ import annotations

import os
from typing import Any

import anyio.to_thread
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

from duet.envs.webshop.backend import SlotBusy, UnknownSession, WebShopBackend

#: Concurrent episode leases. Generous, because a lease is mostly spent waiting
#: on the policy rather than in the environment.
NUM_SLOTS = int(os.environ.get("DUET_ENV_SLOTS", "32"))
#: Concurrent env calls. One: WebShop steps contend rather than overlap, so
#: threading measurably slows the environment down (see WebShopBackend).
MAX_ENV_WORKERS = int(os.environ.get("DUET_ENV_WORKERS", "1"))
#: Small catalogue for smoke runs; unset means the full 1.18M products.
NUM_PRODUCTS = int(p) if (p := os.environ.get("DUET_ENV_NUM_PRODUCTS")) else None
#: Idle seconds before a lease is treated as abandoned and reclaimed. Well above
#: any real gap between two steps of a live episode, so only a client that went
#: away trips it.
LEASE_TTL = float(os.environ.get("DUET_ENV_LEASE_TTL", "600"))

app = FastAPI(title="DuetHarness WebShop env service")
_backend: WebShopBackend | None = None


def backend() -> WebShopBackend:
    if _backend is None:
        raise HTTPException(status_code=503, detail="backend still booting")
    return _backend


@app.on_event("startup")
async def _boot() -> None:
    global _backend
    # Starlette's default thread pool is 40; every slot needs a thread to be
    # able to block in the env at the same time.
    limiter = anyio.to_thread.current_default_thread_limiter()
    limiter.total_tokens = max(limiter.total_tokens, NUM_SLOTS + 8)
    _backend = await anyio.to_thread.run_sync(
        lambda: WebShopBackend(
            num_slots=NUM_SLOTS,
            num_products=NUM_PRODUCTS,
            max_env_workers=MAX_ENV_WORKERS,
            lease_ttl=LEASE_TTL,
        )
    )


@app.get("/health")
def health() -> dict[str, Any]:
    if _backend is None:
        return {"ready": False}
    return _backend.health()


@app.post("/session")
def open_session(payload: dict[str, Any]) -> dict[str, Any]:
    try:
        return backend().open_session(
            goal_index=int(payload["goal_index"]),
            timeout=float(payload.get("timeout", 300.0)),
        )
    except KeyError as exc:
        raise HTTPException(status_code=422, detail=f"missing field {exc}") from exc
    except SlotBusy as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/session/{session_id}/step")
def step(session_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    try:
        return backend().step(session_id, str(payload["action"]))
    except UnknownSession as exc:
        raise HTTPException(status_code=404, detail=f"unknown session {exc}") from exc
    except KeyError as exc:
        raise HTTPException(status_code=422, detail=f"missing field {exc}") from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.delete("/session/{session_id}")
def close_session(session_id: str) -> dict[str, Any]:
    try:
        return backend().close_session(session_id)
    except UnknownSession:
        # Closing twice is not an error: the driver closes in a finally block.
        return {"closed": session_id, "env_steps": 0}


@app.exception_handler(RuntimeError)
def _runtime_error(_request: Any, exc: RuntimeError) -> JSONResponse:
    return JSONResponse(status_code=500, content={"detail": str(exc)})

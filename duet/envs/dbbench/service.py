"""HTTP front for `DBBenchBackend`.

Handlers are sync `def` so Starlette runs them on its thread pool, which lets
leases overlap while waiting on the policy. SQLite connections are per-slot and
do not share state; MySQL talks to one shared server, one schema per episode.
"""

from __future__ import annotations

import os
from typing import Any

import anyio.to_thread
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

from duet.envs.dbbench.backend import DBBenchBackend, SlotBusy, UnknownSession

NUM_SLOTS = int(os.environ.get("DUET_DBBENCH_SLOTS", "32"))
LEASE_TTL = float(os.environ.get("DUET_DBBENCH_LEASE_TTL", "600"))
ENGINE = os.environ.get("DUET_DBBENCH_ENGINE", "sqlite")

app = FastAPI(title="DuetHarness DBBench env service")
_backend: DBBenchBackend | None = None


def backend() -> DBBenchBackend:
    if _backend is None:
        raise HTTPException(status_code=503, detail="backend still booting")
    return _backend


@app.on_event("startup")
async def _boot() -> None:
    global _backend
    limiter = anyio.to_thread.current_default_thread_limiter()
    limiter.total_tokens = max(limiter.total_tokens, NUM_SLOTS + 8)
    _backend = await anyio.to_thread.run_sync(
        lambda: DBBenchBackend(num_slots=NUM_SLOTS, lease_ttl=LEASE_TTL, engine=ENGINE)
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
        return {"closed": session_id, "env_steps": 0}


@app.exception_handler(RuntimeError)
def _runtime_error(_request: Any, exc: RuntimeError) -> JSONResponse:
    return JSONResponse(status_code=500, content={"detail": str(exc)})

"""Client for the DBBench env service."""

from __future__ import annotations

import os

from duet.config import dbbench_service_url
from duet.envs.dbbench.adapter import DBBenchAdapter
from duet.envs.dbbench.types import Observation, SessionHandle, StepOutcome
from duet.envs.http_client import AllSlotsBusy, EnvServiceError, HttpEnvClient


def service_urls() -> list[str]:
    raw = os.environ.get("DUET_DBBENCH_SERVICE_URLS")
    if raw:
        return [u.strip().rstrip("/") for u in raw.split(",") if u.strip()]
    return [dbbench_service_url().rstrip("/")]


class DBBenchClient(HttpEnvClient):
    """Async handle on one or more DBBench env services."""

    adapter = DBBenchAdapter()
    handle_cls = SessionHandle
    outcome_cls = StepOutcome
    default_urls = staticmethod(service_urls)


__all__ = [
    "AllSlotsBusy",
    "DBBenchClient",
    "EnvServiceError",
    "Observation",
    "SessionHandle",
    "StepOutcome",
    "service_urls",
]

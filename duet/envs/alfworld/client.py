"""Client for the ALFWorld env service.

Several base URLs matter more here than on the WebShop side. TextWorld cannot be
called concurrently at all -- its PDDL layer has a shared parser that a second
thread corrupts -- so a single service steps one game at a time, and replicas are
the only way to raise throughput. Point `DUET_ALFWORLD_SERVICE_URLS` at all of
them and episodes spread across them round-robin.
"""

from __future__ import annotations

import os

from duet.config import alfworld_service_url
from duet.envs.alfworld.adapter import ALFWorldAdapter
from duet.envs.alfworld.types import Observation, SessionHandle, StepOutcome
from duet.envs.http_client import AllSlotsBusy, EnvServiceError, HttpEnvClient


def service_urls() -> list[str]:
    """`DUET_ALFWORLD_SERVICE_URLS` (comma-separated) wins over the single-URL setting."""
    raw = os.environ.get("DUET_ALFWORLD_SERVICE_URLS")
    if raw:
        return [u.strip().rstrip("/") for u in raw.split(",") if u.strip()]
    return [alfworld_service_url().rstrip("/")]


class ALFWorldClient(HttpEnvClient):
    """Async handle on one or more ALFWorld env services."""

    adapter = ALFWorldAdapter()
    handle_cls = SessionHandle
    outcome_cls = StepOutcome
    default_urls = staticmethod(service_urls)


__all__ = [
    "ALFWorldClient",
    "AllSlotsBusy",
    "EnvServiceError",
    "Observation",
    "SessionHandle",
    "StepOutcome",
    "service_urls",
]

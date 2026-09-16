"""Client for the WebShop env service.

Takes a list of base URLs so the multi-process fallback (several services on
different ports, each with its own 14GB catalogue) needs no change on the loop
side: episodes are handed out round-robin, and a service that reports every slot
busy is skipped rather than waited on.

The transport lives in `duet.envs.http_client`; what is WebShop's here is the
wire types, the adapter, and where to look for a service.
"""

from __future__ import annotations

import os

from duet.config import webshop_service_url
from duet.envs.http_client import AllSlotsBusy, EnvServiceError, HttpEnvClient
from duet.envs.webshop.adapter import WebShopAdapter
from duet.envs.webshop.types import Page, SessionHandle, StepOutcome


def service_urls() -> list[str]:
    """`DUET_ENV_SERVICE_URLS` (comma-separated) wins over the single-URL setting."""
    raw = os.environ.get("DUET_ENV_SERVICE_URLS")
    if raw:
        return [u.strip().rstrip("/") for u in raw.split(",") if u.strip()]
    return [webshop_service_url().rstrip("/")]


class WebShopClient(HttpEnvClient):
    """Async handle on one or more WebShop env services."""

    adapter = WebShopAdapter()
    handle_cls = SessionHandle
    outcome_cls = StepOutcome
    default_urls = staticmethod(service_urls)


__all__ = [
    "AllSlotsBusy",
    "EnvServiceError",
    "Page",
    "SessionHandle",
    "StepOutcome",
    "WebShopClient",
    "service_urls",
]

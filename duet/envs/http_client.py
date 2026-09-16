"""Shared HTTP plumbing for env service clients.

Both benchmarks run their environment behind a service, for the same reason: the
env and the training loop cannot share one interpreter. What differs between them
is the wire types and the action language, not the transport, so the transport
lives here once. The subtle part is `open_session`, and having two copies of it
would mean fixing one and forgetting the other.

Multiple base URLs are supported because that is how both benchmarks scale past
one process -- WebShop because its catalogue cannot be shared, ALFWorld because
TextWorld cannot be called concurrently at all. Episodes go round-robin, and a
service reporting every slot busy is skipped rather than waited on.
"""

from __future__ import annotations

import itertools
from typing import Any

import httpx


class EnvServiceError(RuntimeError):
    pass


class AllSlotsBusy(EnvServiceError):
    pass


class HttpEnvClient:
    """Async handle on one or more env services for a single benchmark."""

    #: The action language that goes with this wire format. An episode reads it
    #: off the client rather than being handed one, so a client and an adapter
    #: from different benchmarks cannot be paired by accident.
    adapter: Any = None
    #: Wire types, which is all that differs between benchmarks here.
    handle_cls: type
    outcome_cls: type

    @staticmethod
    def default_urls() -> list[str]:
        raise NotImplementedError

    def __init__(
        self,
        urls: list[str] | None = None,
        timeout: float = 600.0,
        open_timeout: float = 300.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.urls = urls or self.default_urls()
        self.open_timeout = open_timeout
        self._client = httpx.AsyncClient(timeout=timeout, transport=transport)
        self._rotation = itertools.cycle(range(len(self.urls)))
        #: Which service a session lives on, so steps go back to the right one.
        self._session_host: dict[str, str] = {}

    async def aclose(self) -> None:
        await self._client.aclose()

    async def __aenter__(self) -> HttpEnvClient:
        return self

    async def __aexit__(self, *_exc: Any) -> None:
        await self.aclose()

    async def health(self) -> list[dict[str, Any]]:
        out = []
        for url in self.urls:
            response = await self._client.get(f"{url}/health")
            out.append({"url": url, **response.json()})
        return out

    async def open_session(self, goal_index: int) -> Any:
        # One pass over the services with a short per-service wait, then a
        # blocking attempt on a single service. Spreading the first pass keeps a
        # transiently full service from serialising the whole batch, while the
        # blocking retry avoids busy-looping when everything really is full.
        errors: list[str] = []
        # One offset per call, then the services in order from it. Drawing a value
        # per service instead would consume exactly one full cycle each call and
        # so always start at the same service -- round-robin in name only, with
        # every episode piling onto the first service until it returns 503.
        start = next(self._rotation)
        order = [self.urls[(start + i) % len(self.urls)] for i in range(len(self.urls))]
        for url in order:
            try:
                payload = await self._post(
                    url, "/session", {"goal_index": goal_index, "timeout": 0.0}
                )
            except AllSlotsBusy as exc:
                errors.append(f"{url}: {exc}")
                continue
            return self._remember(url, payload)

        url = order[0]
        try:
            payload = await self._post(
                url, "/session", {"goal_index": goal_index, "timeout": self.open_timeout}
            )
        except AllSlotsBusy as exc:
            raise AllSlotsBusy(f"every env service is saturated: {errors + [str(exc)]}") from exc
        return self._remember(url, payload)

    async def step(self, session_id: str, action: str) -> Any:
        url = self._session_host.get(session_id)
        if url is None:
            raise EnvServiceError(f"session {session_id} was never opened by this client")
        payload = await self._post(url, f"/session/{session_id}/step", {"action": action})
        return self.outcome_cls.from_dict(payload)

    async def close_session(self, session_id: str) -> None:
        url = self._session_host.pop(session_id, None)
        if url is None:
            return
        await self._client.delete(f"{url}/session/{session_id}")

    def _remember(self, url: str, payload: dict[str, Any]) -> Any:
        handle = self.handle_cls.from_dict(payload)
        self._session_host[handle.session_id] = url
        return handle

    async def _post(self, url: str, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        response = await self._client.post(f"{url}{path}", json=payload)
        if response.status_code == 503:
            raise AllSlotsBusy(_detail(response))
        if response.status_code >= 400:
            raise EnvServiceError(f"{response.status_code} from {path}: {_detail(response)}")
        return response.json()


def _detail(response: httpx.Response) -> str:
    try:
        return str(response.json().get("detail", response.text))
    except Exception:
        return response.text


__all__ = ["AllSlotsBusy", "EnvServiceError", "HttpEnvClient"]

"""The shared env-service transport, against a mock service.

This plumbing had no unit coverage while it lived inside the WebShop client, and
the part worth covering is `open_session`: one non-blocking pass over every
service, then one blocking attempt. Getting that wrong is not obvious from
reading it -- a transiently full service would serialise a whole batch, or a
saturated pool would busy-loop -- and both benchmarks now depend on it.
"""

from __future__ import annotations

import httpx
import pytest

from duet.envs.alfworld.client import ALFWorldClient
from duet.envs.http_client import AllSlotsBusy, EnvServiceError
from duet.envs.webshop.client import WebShopClient

OBSERVATION = {"text": "You are in a room.", "admissible": ["look"]}


class MockService:
    """A service whose per-URL behaviour the test dictates."""

    def __init__(self, busy: set[str] | None = None, fail: set[str] | None = None) -> None:
        self.busy = busy or set()
        self.fail = fail or set()
        #: (host, method, path, blocking timeout) in call order.
        self.calls: list[tuple[str, str, str, float]] = []

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self._handle)

    def _handle(self, request: httpx.Request) -> httpx.Response:
        host = f"{request.url.scheme}://{request.url.host}:{request.url.port}"
        payload = {}
        if request.method == "POST" and request.content:
            import json

            payload = json.loads(request.content)
        self.calls.append((host, request.method, request.url.path, payload.get("timeout", -1.0)))

        if host in self.fail:
            return httpx.Response(500, json={"detail": "backend exploded"})
        if host in self.busy:
            return httpx.Response(503, json={"detail": "no free env slot after 0.0s"})
        if request.url.path == "/session":
            return httpx.Response(
                200,
                json={
                    "session_id": f"s-{host[-4:]}",
                    "goal_index": payload.get("goal_index", 0),
                    "instruction_text": "Your task is to: look around.",
                    "observation": OBSERVATION,
                },
            )
        if request.url.path.endswith("/step"):
            return httpx.Response(
                200,
                json={
                    "observation": OBSERVATION,
                    "reward": 1.0,
                    "done": True,
                    "action_recognised": True,
                    "verbose_info": {"won": True},
                },
            )
        return httpx.Response(200, json={"ready": True})


URLS = ["http://127.0.0.1:1", "http://127.0.0.1:2", "http://127.0.0.1:3"]


def client(service: MockService, urls: list[str] | None = None) -> ALFWorldClient:
    return ALFWorldClient(urls=urls or URLS, transport=service.transport())


async def test_the_first_pass_asks_every_service_without_blocking():
    """A full service must be skipped, not waited on, or one stalls the batch."""
    service = MockService(busy={URLS[0], URLS[1]})
    async with client(service) as handle:
        session = await handle.open_session(7)

    assert session.session_id.endswith("1:3")
    opens = [c for c in service.calls if c[2] == "/session"]
    assert [c[0] for c in opens] == URLS
    # Every attempt in the first pass carries a zero timeout.
    assert {c[3] for c in opens} == {0.0}


async def test_a_saturated_pool_falls_back_to_one_blocking_attempt():
    service = MockService(busy=set(URLS))
    async with client(service) as handle:
        with pytest.raises(AllSlotsBusy, match="every env service is saturated"):
            await handle.open_session(7)

    opens = [c for c in service.calls if c[2] == "/session"]
    # Three non-blocking, then exactly one that is willing to wait.
    assert len(opens) == 4
    assert [c[3] for c in opens[:3]] == [0.0, 0.0, 0.0]
    assert opens[3][3] > 0


async def test_steps_go_back_to_the_service_that_holds_the_session():
    service = MockService(busy={URLS[0]})
    async with client(service) as handle:
        session = await handle.open_session(7)
        outcome = await handle.step(session.session_id, "look")
        await handle.close_session(session.session_id)

    assert outcome.done and outcome.reward == 1.0
    host_of_session = URLS[1]
    assert all(c[0] == host_of_session for c in service.calls if c[2] != "/session")


async def test_episodes_spread_across_services():
    """Round-robin, so a batch does not pile onto whichever service is listed first."""
    service = MockService()
    async with client(service) as handle:
        for goal in range(6):
            await handle.open_session(goal)

    opens = [c[0] for c in service.calls if c[2] == "/session"]
    assert opens == URLS + URLS


async def test_a_step_on_an_unknown_session_says_so():
    service = MockService()
    async with client(service) as handle:
        with pytest.raises(EnvServiceError, match="never opened by this client"):
            await handle.step("nonexistent", "look")


async def test_closing_an_unknown_session_is_silent():
    """The driver closes in a `finally`, so this must not mask the real error."""
    service = MockService()
    async with client(service) as handle:
        await handle.close_session("nonexistent")
    assert not service.calls


async def test_a_server_error_is_not_mistaken_for_a_full_pool():
    service = MockService(fail=set(URLS))
    async with client(service) as handle:
        with pytest.raises(EnvServiceError) as caught:
            await handle.open_session(7)
    assert not isinstance(caught.value, AllSlotsBusy)
    assert "backend exploded" in str(caught.value)


# -- what stays benchmark-specific -------------------------------------------


def test_each_client_carries_its_own_adapter_and_wire_types():
    assert WebShopClient.adapter.name == "webshop"
    assert ALFWorldClient.adapter.name == "alfworld"
    assert WebShopClient.handle_cls is not ALFWorldClient.handle_cls
    assert WebShopClient.outcome_cls is not ALFWorldClient.outcome_cls


def test_the_two_benchmarks_default_to_different_ports():
    assert WebShopClient.default_urls() != ALFWorldClient.default_urls()


def test_replica_urls_come_from_the_benchmarks_own_variable(monkeypatch):
    monkeypatch.setenv("DUET_ALFWORLD_SERVICE_URLS", "http://a:1/, http://b:2")
    assert ALFWorldClient.default_urls() == ["http://a:1", "http://b:2"]
    # WebShop reads a different variable, so one benchmark's replicas cannot be
    # pointed at the other's service by accident.
    monkeypatch.delenv("DUET_ALFWORLD_SERVICE_URLS")
    monkeypatch.setenv("DUET_ENV_SERVICE_URLS", "http://c:3")
    assert WebShopClient.default_urls() == ["http://c:3"]
    assert ALFWorldClient.default_urls() != ["http://c:3"]

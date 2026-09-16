"""Shared fixtures. Nothing here touches the real WebShop catalogue."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from duet.envs.webshop.tasks import TaskRef  # noqa: E402
from duet.harness.h0 import empty_harness, initial_harness  # noqa: E402
from tests.fake_env import FakeWebShopEnv  # noqa: E402


@pytest.fixture
def task() -> TaskRef:
    return TaskRef(
        goal_index=500,
        instruction_text=(
            "i need a small end table that is easy to assemble; pick a blue-coated "
            "steel frame that won't rust, and price lower than 80.00 dollars"
        ),
        split="dev",
    )


@pytest.fixture
def env() -> FakeWebShopEnv:
    return FakeWebShopEnv()


@pytest.fixture
def h0():
    return initial_harness()


@pytest.fixture
def h_empty():
    return empty_harness()

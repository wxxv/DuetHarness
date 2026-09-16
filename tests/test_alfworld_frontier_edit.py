"""ALFWorld frontier-edit schema matches the WebShop paper protocol."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

SCRIPTS = (
    Path(__file__).resolve().parents[1]
    / "Harness-R1/code/life-harness/AgentBench/scripts"
)
sys.path.insert(0, str(SCRIPTS))

from harness_r1_patch import PatchValidationError, schema_prompt  # noqa: E402


def test_alfworld_frontier_edit_is_code_hook_only():
    text = schema_prompt(
        "alfworld",
        response_protocol="full_think_patch",
        schema_style="alfworld_frontier_edit_v1",
    )
    assert "Use add_code_hook only" in text
    assert "Do not assume" in text
    assert "no required stage machine" in text.lower() or "There is no required stage machine" in text
    assert "getattr" in text
    assert "find/take/transform/put" in text


def test_alfworld_frontier_edit_rejects_webshop_bench():
    with pytest.raises(PatchValidationError, match="ALFWorld"):
        schema_prompt(
            "webshop",
            response_protocol="full_think_patch",
            schema_style="alfworld_frontier_edit_v1",
        )

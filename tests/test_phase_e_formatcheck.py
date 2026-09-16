"""The format check, and the interval that keeps it from being over-read."""

from __future__ import annotations

import json

import pytest

from duet.harness.h0 import initial_harness
from duet.phase_e.editor import parse_response
from duet.phase_e.formatcheck import assess, wilson

LEGAL_CODE = (
    "def hook(ctx, nb):\n"
    '    if ctx["budget"]["steps_left"] < 2:\n'
    '        return {"kind": "inject_guidance", "message": "buy the best match now"}\n'
    "    return None\n"
)


def a_reply(code: str = LEGAL_CODE, *, hook: str = "on_before_decision") -> str:
    payload = json.dumps(
        {"actions": [{"type": "add_hook", "hook": hook, "hook_id": "fc.test", "code": code}]}
    )
    return f"reasoning about the failure</think>\n<patch>{payload}</patch>"


def test_an_interval_stays_inside_the_unit_range_at_the_ends():
    # The normal approximation goes below zero here, and a negative lower bound
    # on a rate is the kind of output that gets a tool ignored.
    low, high = wilson(0, 32)
    assert low == 0.0 and 0.0 < high < 0.2
    low, high = wilson(32, 32)
    assert high == 1.0 and 0.8 < low < 1.0


def test_an_interval_is_wide_enough_to_cover_the_spread_we_measured():
    # Two runs of one untrained model over the same packets scored 22/32 and
    # 11/32. An interval that called those incompatible would be lying about
    # what this many samples can resolve.
    low, _high = wilson(22, 32)
    _low, high = wilson(11, 32)
    assert low < high, "22/32 and 11/32 must have overlapping intervals at n=32"


def test_an_interval_narrows_as_samples_accumulate():
    narrow = wilson(64, 128)
    wide = wilson(16, 32)
    assert (narrow[1] - narrow[0]) < (wide[1] - wide[0])


def test_no_samples_is_reported_rather_than_dividing_by_zero():
    assert wilson(0, 0) == (0.0, 0.0)


def test_a_legal_patch_is_counted_and_its_actions_recorded():
    spec = initial_harness()
    result = assess([parse_response(a_reply(), index=0)], spec)
    assert result["legal"] == 1
    assert result["parsed"] == 1
    assert result["actions"] == {"add_hook": 1}
    assert result["closed_think"] == 1
    assert result["with_think"] == 1


def test_a_patch_the_sandbox_refuses_parses_but_does_not_count_as_legal():
    # The distinction is the whole point: a reply can be well-formed JSON and
    # still be rejected, and those two failures need different fixes.
    spec = initial_harness()
    forbidden = "def hook(ctx, nb):\n    return getattr(ctx, 'observation', None)\n"
    result = assess([parse_response(a_reply(forbidden), index=0)], spec)
    assert result["parsed"] == 1
    assert result["legal"] == 0
    assert result["illegal_reasons"], "a rejection must say why"


def test_an_unparseable_reply_is_reported_with_its_error():
    spec = initial_harness()
    result = assess([parse_response("no patch here at all", index=0)], spec)
    assert result["parsed"] == 0
    assert result["legal"] == 0
    assert result["parse_errors"]


def test_rates_are_taken_over_every_sample_not_only_the_parseable_ones():
    # Dividing legal by parsed would report a model that answers once in ten
    # as though it were perfect.
    spec = initial_harness()
    proposals = [parse_response(a_reply(), index=0), parse_response("nothing", index=1)]
    result = assess(proposals, spec)
    assert result["legal_rate"] == pytest.approx(0.5)
    assert result["parse_rate"] == pytest.approx(0.5)

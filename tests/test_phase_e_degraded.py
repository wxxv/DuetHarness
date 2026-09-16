"""The deliberately broken harnesses, checked for being broken the intended way.

A degradation that does not install, or that quietly stays inside the range the
editor considers healthy, produces a probe run that costs the same as a real one
and yields nothing. These are cheap enough to assert.

Every case runs against both benchmarks, because "broken" is a claim about an
environment and does not travel on its own: the same `max_steps` that cripples a
WebShop episode is generous in a game budgeted fifty, and `starved` turned out
not to degrade ALFWorld at all.
"""

from __future__ import annotations

import pytest

from duet.envs.registry import BENCHMARK_NAMES
from duet.harness.h0 import initial_harness
from duet.harness.hooks import param_specs
from duet.harness.runtime import HarnessRuntime
from duet.phase_e.degraded import (
    DEGRADED_HARNESSES,
    INTENDED_ACTION,
    degraded_names,
    load_degraded,
)

#: Every (benchmark, degradation) pair that exists, so a name added to one side
#: and forgotten on the other is still covered.
CASES = [(bench, name) for bench in BENCHMARK_NAMES for name in degraded_names(bench)]


@pytest.mark.parametrize("benchmark,name", CASES)
def test_every_degraded_harness_installs(benchmark: str, name: str) -> None:
    # The sandbox rejects at compile time, so a hook written to be harmful still
    # has to be legal -- otherwise the run dies at startup instead of measuring.
    HarnessRuntime(load_degraded(name, benchmark))


@pytest.mark.parametrize("benchmark,name", CASES)
def test_a_degradation_keeps_every_hook_h0_had(benchmark: str, name: str) -> None:
    # The teacher is meant to find what was added or moved, against a harness it
    # otherwise recognises. Dropping an h0 hook would change two things at once
    # and leave the reward unable to say which one mattered.
    installed = {entry.hook_id for entry in load_degraded(name, benchmark).hooks}
    assert {entry.hook_id for entry in initial_harness(benchmark).hooks} <= installed


@pytest.mark.parametrize("benchmark,name", CASES)
def test_a_degraded_parameter_stays_inside_the_range_set_param_accepts(
    benchmark: str, name: str
) -> None:
    # A value outside the range cannot be repaired by the action it is meant to
    # provoke, which would make the demonstration impossible to write. The range
    # is the benchmark's own: ALFWorld floors `max_obs_chars` far higher.
    for key, value in load_degraded(name, benchmark).params.items():
        kind, low, high, _default = param_specs(benchmark)[key]
        assert isinstance(value, kind)
        assert low <= value <= high, f"{name}: {key}={value} is outside [{low}, {high}]"


@pytest.mark.parametrize("benchmark,name", CASES)
def test_each_degradation_actually_departs_from_h0(benchmark: str, name: str) -> None:
    base = initial_harness(benchmark)
    degraded = load_degraded(name, benchmark)
    added = len(degraded.hooks) > len(base.hooks)
    retuned = degraded.params != base.params
    assert added or retuned, f"{name} is h0 under another name"


@pytest.mark.parametrize("benchmark,name", CASES)
def test_a_degradation_is_built_for_the_benchmark_it_was_asked_for(
    benchmark: str, name: str
) -> None:
    # Otherwise it reaches `Episode` and fails there against the wrong action
    # language, one layer too late to say what was actually wrong.
    assert load_degraded(name, benchmark).benchmark == benchmark


def test_every_degradation_says_which_action_it_is_for():
    assert set(INTENDED_ACTION) == set(DEGRADED_HARNESSES)
    # These two are the actions h0 cannot demonstrate; anything else here means
    # the run would have been cheaper against h0 itself.
    assert set(INTENDED_ACTION.values()) <= {"delete_hook", "set_param", "replace_hook"}
    # Every benchmark's names have to be covered, not just the default's.
    for benchmark in BENCHMARK_NAMES:
        assert set(degraded_names(benchmark)) <= set(INTENDED_ACTION)


def test_each_benchmark_keeps_a_source_for_both_actions_h0_cannot_write():
    # A benchmark that dropped a degradation would silently lose an action from
    # its cold-start corpus, and the loss would only show up as an editor that
    # never deletes a hook after ten rounds of adding them.
    for benchmark in BENCHMARK_NAMES:
        provoked = {INTENDED_ACTION[name] for name in degraded_names(benchmark)}
        assert {"delete_hook", "set_param"} <= provoked, benchmark


def test_the_hurried_budget_is_a_fraction_of_the_benchmarks_own():
    # Six steps is punishing where the default is fifteen and irrelevant where
    # it is fifty, so the number cannot be shared even though the name is.
    for benchmark in BENCHMARK_NAMES:
        default = param_specs(benchmark)["max_steps"][3]
        assert load_degraded("hurried", benchmark).param("max_steps") < default / 2


def test_starved_is_refused_where_it_would_truncate_nothing():
    """ALFWorld's observations are smaller than its smallest legal budget.

    Measured against the live service: median rendering 553 characters, largest
    1,805, against a `max_obs_chars` floor of 2,400 -- which exists to guarantee
    the admissible command list survives truncation. The leg would have bought a
    batch of episodes identical to h0's and called it a degradation.
    """
    assert load_degraded("starved", "webshop").param("max_obs_chars") == 300
    assert "starved" not in degraded_names("alfworld")
    assert "starved" not in degraded_names("dbbench")
    with pytest.raises(ValueError, match="unknown degraded harness"):
        load_degraded("starved", "alfworld")
    with pytest.raises(ValueError, match="unknown degraded harness"):
        load_degraded("starved", "dbbench")


def test_an_unknown_name_is_refused():
    with pytest.raises(ValueError, match="unknown degraded harness"):
        load_degraded("no_such_harness")


def test_an_unknown_benchmark_is_refused():
    with pytest.raises(ValueError, match="no degraded harnesses"):
        load_degraded("nagging", "atari")

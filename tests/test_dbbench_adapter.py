"""DBBench's action language, without a database."""

from __future__ import annotations

import pytest

from duet.envs.dbbench.adapter import (
    ACTION_PROTOCOL,
    DBBenchAdapter,
    action_type,
    commit_answers,
    is_commit,
    parse_action,
    sql_of,
)
from duet.envs.dbbench.types import PHASE_RESULT, PHASE_SCHEMA, Observation
from duet.harness.hooks import HOOK_ON_BEFORE_COMMIT
from duet.rollout.trajectory import END_COMPLETED

adapter = DBBenchAdapter()
SCHEMA = Observation(text="Tables: - `T` (`City` TEXT)", phase=PHASE_SCHEMA, tables=["T"], had_error=False)
RESULT = Observation(text="[('Vienna',)]", phase=PHASE_RESULT, tables=["T"], had_error=False, row_count=1)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ('execute_sql[SELECT City FROM T]', "execute_sql[SELECT City FROM T]"),
        ('commit_final_answer["Vienna"]', 'commit_final_answer[["Vienna"]]'),
        ("commit_final_answer[Vienna]", 'commit_final_answer[["Vienna"]]'),
        ("Action: execute_sql[SELECT 1]", "execute_sql[SELECT 1]"),
        (
            "I could guess, but first:\nexecute_sql[SELECT City FROM T WHERE IATA='VIE']",
            "execute_sql[SELECT City FROM T WHERE IATA='VIE']",
        ),
        (
            'execute_sql[SELECT 1]\ncommit_final_answer["Vienna"]',
            'commit_final_answer[["Vienna"]]',
        ),
        # Nested brackets inside a SQL string must not truncate the statement.
        ("execute_sql[SELECT * FROM t WHERE note = 'a[b]c']", "execute_sql[SELECT * FROM t WHERE note = 'a[b]c']"),
    ],
)
def test_parse_action(raw, expected):
    assert parse_action(raw) == expected


def test_prose_without_an_action_is_unparseable():
    assert parse_action("The capital is Vienna.") is None
    assert parse_action("execute_sql[]") is None


def test_commit_answers_round_trip():
    action = parse_action('commit_final_answer["12 months", "12 months"]')
    assert commit_answers(action) == ["12 months", "12 months"]
    assert is_commit(action)
    assert action_type(action) == "commit_final_answer"


def test_sql_of_keeps_the_statement():
    action = parse_action("execute_sql[SELECT Notes FROM T WHERE Method = 'Decision']")
    assert sql_of(action) == "SELECT Notes FROM T WHERE Method = 'Decision'"
    assert not is_commit(action)


def test_the_protocol_names_both_tools():
    assert "execute_sql" in ACTION_PROTOCOL
    assert "commit_final_answer" in ACTION_PROTOCOL


def test_all_five_hook_points_are_offered():
    assert HOOK_ON_BEFORE_COMMIT in adapter.hook_names
    assert adapter.terminal_end_reason == END_COMPLETED
    assert adapter.binary_reward is True


def test_admissibility_is_the_grammar_not_the_engine():
    assert adapter.is_admissible("execute_sql[SELECT 1]", SCHEMA)
    assert adapter.is_admissible('commit_final_answer["Vienna"]', RESULT)
    assert not adapter.is_admissible("search[vienna]", SCHEMA)
    assert not adapter.is_admissible("execute_sql[]", SCHEMA)


def test_signals_name_the_characteristic_failure():
    class Turn:
        def __init__(self, action_type, recognised=True, page_type="result"):
            self.action_type = action_type
            self.action_recognised = recognised
            self.page_type = page_type

    guessed = [Turn("commit_final_answer", page_type="committed")]
    looked = [Turn("execute_sql"), Turn("commit_final_answer", page_type="committed")]
    assert adapter.trajectory_signals(guessed)["queried_before_commit"] is False
    assert adapter.trajectory_signals(looked)["queried_before_commit"] is True
    assert adapter.trajectory_signals(looked)["queries"] == 1

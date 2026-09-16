"""The DBBench backend against a live SQLite slot, no HTTP."""

from __future__ import annotations

from duet.envs.dbbench.backend import DBBenchBackend
from duet.envs.dbbench.tasks import all_tasks
from duet.harness.h0 import initial_harness
from duet.harness.runtime import HarnessRuntime


def test_h0_compiles_for_dbbench():
    HarnessRuntime(initial_harness("dbbench"))


def test_a_select_task_scores_when_the_label_is_committed():
    tasks = all_tasks()
    goal_index = next(
        index
        for index, record in tasks.items()
        if record.get("operation_family") == "SELECT" and record.get("label") == ["Vienna"]
    )
    backend = DBBenchBackend(num_slots=1, engine="sqlite")
    handle = backend.open_session(goal_index, timeout=5.0)
    assert "Vienna" not in handle["observation"]["text"]
    assert handle["observation"]["phase"] == "schema"

    lookup = backend.step(
        handle["session_id"],
        "execute_sql[SELECT City FROM `Airport Information` WHERE IATA='VIE']",
    )
    assert lookup["action_recognised"]
    assert lookup["done"] is False
    assert "Vienna" in lookup["observation"]["text"]

    done = backend.step(handle["session_id"], 'commit_final_answer["Vienna"]')
    assert done["done"]
    assert done["reward"] == 1.0
    assert done["verbose_info"]["is_correct"] is True
    backend.close_session(handle["session_id"])


def test_an_insert_is_graded_by_table_hash_not_the_committed_array():
    tasks = all_tasks()
    goal_index = next(
        index
        for index, record in tasks.items()
        if record.get("origin") == "test" and record.get("operation_family") == "INSERT"
    )
    record = tasks[goal_index]
    sql = (record.get("sql") or {}).get("query") if isinstance(record.get("sql"), dict) else ""
    if not sql:
        label = record.get("label") or []
        sql = label[0] if label else ""
    assert sql

    backend = DBBenchBackend(num_slots=1, engine="sqlite")
    handle = backend.open_session(goal_index, timeout=5.0)
    ran = backend.step(handle["session_id"], f"execute_sql[{sql}]")
    assert ran["action_recognised"]
    done = backend.step(handle["session_id"], 'commit_final_answer["anything"]')
    assert done["done"]
    assert done["verbose_info"]["family"] == "INSERT"
    assert done["reward"] == 1.0, done["verbose_info"]
    backend.close_session(handle["session_id"])


def test_guessing_from_the_schema_fails_a_select():
    tasks = all_tasks()
    goal_index = next(
        index
        for index, record in tasks.items()
        if record.get("label") == ["Vienna"]
    )
    backend = DBBenchBackend(num_slots=1, engine="sqlite")
    handle = backend.open_session(goal_index, timeout=5.0)
    done = backend.step(handle["session_id"], 'commit_final_answer["Rome"]')
    assert done["done"]
    assert done["reward"] == 0.0
    backend.close_session(handle["session_id"])

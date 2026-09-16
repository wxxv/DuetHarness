"""Scoring and schema rendering, without the env service."""

from __future__ import annotations

from duet.envs.dbbench.database import SQLiteEpisodeDB, apply_gold_sql
from duet.envs.dbbench.schema import (
    compare_results,
    gold_sql,
    render_schema,
    rewrite_sql_for_sqlite,
    table_hash,
    table_names,
)
from duet.envs.dbbench.tasks import GOLD_FIELDS, load_gold_records
from duet.harness.context import FORBIDDEN_CONTEXT_KEYS


RECORD = {
    "description": "VIE is the IATA for which city?",
    "instruction_text": "VIE is the IATA for which city?",
    "add_description": "The name of this table is Airport Information, and the headers of this table are City,IATA.",
    "label": ["Vienna"],
    "type": ["other"],
    "table": {
        "table_name": "Airport Information",
        "table_info": {
            "columns": [{"name": "City", "type": "TEXT"}, {"name": "IATA", "type": "TEXT"}],
            "rows": [["Vienna", "VIE"], ["Rome", "FCO"]],
        },
    },
    "sql": {"query": "SELECT City FROM `Airport Information` WHERE IATA='VIE';"},
}


def test_the_opening_schema_names_headers_and_never_rows():
    text = render_schema(RECORD)
    assert "Airport Information" in text
    assert "City" in text
    assert "Vienna" not in text
    assert "VIE" not in text
    assert table_names(RECORD) == ["Airport Information"]


def test_select_answers_compare_the_way_agentbench_does():
    assert compare_results(["Vienna"], ["Vienna"], "SELECT")
    assert compare_results("Vienna", ["Vienna"], "SELECT")
    assert compare_results(["12 months", "12 months"], ["12 months", "12 months"], "SELECT")
    assert compare_results(["2.0"], ["2"], "SELECT")
    assert not compare_results(["Rome"], ["Vienna"], "SELECT")


def test_mutation_hashes_compare_as_strings():
    digest = table_hash([("Vienna", "VIE"), ("Rome", "FCO")])
    assert compare_results(digest, digest, "INSERT")
    assert not compare_results(digest, table_hash([("Rome", "FCO")]), "INSERT")


def test_insert_set_rewrites_to_values():
    sql = "INSERT INTO `Football Teams` SET Team='Papakura City', Location='Papakura'"
    rewritten = rewrite_sql_for_sqlite(sql)
    assert "VALUES" in rewritten
    assert "SET" not in rewritten
    assert "Papakura City" in rewritten


def test_a_select_episode_on_sqlite_matches_the_label():
    db = SQLiteEpisodeDB()
    db.load(RECORD)
    result = db.execute("SELECT City FROM `Airport Information` WHERE IATA='VIE'")
    assert not result.had_error
    assert compare_results([row[0] for row in result.rows or []], RECORD["label"], "SELECT")
    db.close()


def test_gold_sql_on_a_sibling_copy_reproduces_an_insert():
    insert = {
        "type": ["INSERT"],
        "label": ["INSERT INTO T (City) VALUES ('Oslo')"],
        "sql": {"query": "INSERT INTO T (City) VALUES ('Oslo')"},
        "table": {
            "table_name": "T",
            "table_info": {
                "columns": [{"name": "City", "type": "TEXT"}],
                "rows": [["Vienna"]],
            },
        },
    }
    agent = SQLiteEpisodeDB()
    agent.load(insert)
    agent.execute("INSERT INTO T (City) VALUES ('Oslo')")
    gold = SQLiteEpisodeDB()
    gold.load(insert)
    apply_gold_sql(gold, insert, gold_sql(insert))
    assert agent.hash_tables(insert) == gold.hash_tables(insert)
    agent.close()
    gold.close()


def test_dbbench_gold_fields_cannot_reach_a_hook():
    assert GOLD_FIELDS <= FORBIDDEN_CONTEXT_KEYS


def test_a_frozen_select_record_keeps_its_label_out_of_the_schema():
    records = load_gold_records("test")
    select = next(row for row in records if row["operation_family"] == "SELECT")
    assert select["label"]
    schema = render_schema(select)
    for value in select["label"]:
        if value and str(value) not in (select.get("add_description") or ""):
            assert str(value) not in schema

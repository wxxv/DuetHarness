"""Per-episode databases. SQLite is the default; MySQL is optional.

AgentBench spins a MySQL container per task. Shared SQLite (one in-memory
connection per episode) is enough for collection: SELECT is graded against
labels, and mutations are graded by hashing the table the agent left against a
sibling copy that ran the gold SQL on the same engine. Official `answer_md5`
values were computed in MySQL and are used only when that engine is selected.
"""

from __future__ import annotations

import os
import sqlite3
from dataclasses import dataclass
from typing import Any

from duet.envs.dbbench.schema import (
    column_names,
    combined_table_hash,
    format_result,
    init_statements,
    mysql_placeholders,
    quote_ident,
    rewrite_sql_for_sqlite,
    table_hash,
    tables_of,
)


@dataclass
class QueryResult:
    text: str
    rows: list[tuple[Any, ...]] | None
    had_error: bool
    row_count: int | None


class EpisodeDB:
    def load(self, record: dict[str, Any]) -> None:
        raise NotImplementedError

    def execute(self, sql: str) -> QueryResult:
        raise NotImplementedError

    def hash_tables(self, record: dict[str, Any]) -> str:
        raise NotImplementedError

    def close(self) -> None:
        raise NotImplementedError


class SQLiteEpisodeDB(EpisodeDB):
    """One in-memory database, exclusive to this episode."""

    def __init__(self) -> None:
        self._conn = sqlite3.connect(":memory:", check_same_thread=False)
        self._conn.isolation_level = None

    def load(self, record: dict[str, Any]) -> None:
        for sql, data in init_statements(record):
            self._conn.execute(sql, data)

    def execute(self, sql: str) -> QueryResult:
        try:
            cursor = self._conn.execute(sql)
            rows: list[tuple[Any, ...]] | None
            if cursor.description is None:
                rows = []
                self._conn.commit()
            else:
                rows = list(cursor.fetchall())
            return QueryResult(
                text=format_result(rows),
                rows=rows,
                had_error=False,
                row_count=len(rows),
            )
        except Exception as exc:
            try:
                self._conn.rollback()
            except Exception:
                pass
            return QueryResult(text=format_result(None, error=str(exc)), rows=None, had_error=True, row_count=None)

    def hash_tables(self, record: dict[str, Any]) -> str:
        hashes = []
        for table in tables_of(record):
            name = table.get("table_name") or ""
            columns = column_names(table)
            if not name or not columns:
                continue
            select = "SELECT " + ", ".join(quote_ident(column) for column in columns)
            select += f" FROM {quote_ident(name)}"
            rows = list(self._conn.execute(select).fetchall())
            hashes.append(table_hash(rows))
        return combined_table_hash(hashes)

    def close(self) -> None:
        try:
            self._conn.close()
        except Exception:
            pass


class MySQLEpisodeDB(EpisodeDB):
    """One schema on a shared MySQL server, dropped when the episode ends."""

    def __init__(self, database: str, *, host: str, port: int, user: str, password: str) -> None:
        self.database = database
        self._cfg = {"host": host, "port": port, "user": user, "password": password}
        self._conn: Any = None

    def _connect(self, *, with_db: bool) -> Any:
        pymysql = _pymysql()
        cfg = dict(self._cfg)
        if with_db:
            cfg["database"] = self.database
        conn = pymysql.connect(charset="utf8mb4", autocommit=False, **cfg)
        return conn

    def load(self, record: dict[str, Any]) -> None:
        admin = self._connect(with_db=False)
        try:
            with admin.cursor() as cursor:
                cursor.execute(f"CREATE DATABASE `{self.database}`")
            admin.commit()
        finally:
            admin.close()
        self._conn = self._connect(with_db=True)
        for sql, data in init_statements(record):
            with self._conn.cursor() as cursor:
                cursor.execute(mysql_placeholders(sql), data)
        self._conn.commit()

    def execute(self, sql: str) -> QueryResult:
        assert self._conn is not None
        try:
            with self._conn.cursor() as cursor:
                cursor.execute(sql)
                rows = list(cursor.fetchall()) if cursor.description else []
            self._conn.commit()
            return QueryResult(
                text=format_result(rows),
                rows=rows,
                had_error=False,
                row_count=len(rows),
            )
        except Exception as exc:
            try:
                self._conn.rollback()
            except Exception:
                pass
            return QueryResult(text=format_result(None, error=str(exc)), rows=None, had_error=True, row_count=None)

    def hash_tables(self, record: dict[str, Any]) -> str:
        assert self._conn is not None
        hashes = []
        for table in tables_of(record):
            name = table.get("table_name") or ""
            columns = column_names(table)
            if not name or not columns:
                continue
            select = "SELECT " + ", ".join(quote_ident(column) for column in columns)
            select += f" FROM {quote_ident(name)}"
            with self._conn.cursor() as cursor:
                cursor.execute(select)
                rows = list(cursor.fetchall())
            hashes.append(table_hash(rows))
        return combined_table_hash(hashes)

    def close(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None
        admin = None
        try:
            admin = self._connect(with_db=False)
            with admin.cursor() as cursor:
                cursor.execute(f"DROP DATABASE IF EXISTS `{self.database}`")
            admin.commit()
        except Exception:
            pass
        finally:
            if admin is not None:
                try:
                    admin.close()
                except Exception:
                    pass


def apply_gold_sql(db: EpisodeDB, record: dict[str, Any], sql: str) -> QueryResult:
    """Run gold SQL, rewriting MySQL-only forms when the engine is SQLite."""
    if isinstance(db, SQLiteEpisodeDB):
        sql = rewrite_sql_for_sqlite(sql)
    return db.execute(sql)


def open_episode_db(engine: str, database: str) -> EpisodeDB:
    if engine == "mysql":
        return MySQLEpisodeDB(
            database,
            host=os.environ.get("DUET_DBBENCH_MYSQL_HOST", "127.0.0.1"),
            port=int(os.environ.get("DUET_DBBENCH_MYSQL_PORT", "3306")),
            user=os.environ.get("DUET_DBBENCH_MYSQL_USER", "root"),
            password=os.environ.get("DUET_DBBENCH_MYSQL_PASSWORD", ""),
        )
    if engine == "sqlite":
        return SQLiteEpisodeDB()
    raise ValueError(f"unknown dbbench engine {engine!r}")


def _pymysql() -> Any:
    try:
        import pymysql
    except ImportError as exc:
        raise RuntimeError(
            "MySQL engine requested but pymysql is not installed. "
            "pip install pymysql, or start the service with --engine sqlite."
        ) from exc
    return pymysql


__all__ = [
    "EpisodeDB",
    "MySQLEpisodeDB",
    "QueryResult",
    "SQLiteEpisodeDB",
    "apply_gold_sql",
    "open_episode_db",
]

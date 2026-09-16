"""Policy-visible schema rendering, gold SQL, and AgentBench-compatible scoring.

Nothing here talks to a database. The service uses these helpers to build the
opening observation (table names and headers, never rows) and to decide whether
a committed answer matches the gold -- SELECT by label, mutations by table hash.
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
from typing import Any

MUTATIONS = frozenset({"INSERT", "UPDATE", "DELETE"})
#: AgentBench truncates a raw MySQL response at 800 characters.
RESULT_CHAR_LIMIT = 800


def tables_of(record: dict[str, Any]) -> list[dict[str, Any]]:
    raw = record.get("table")
    if raw is None:
        return []
    return raw if isinstance(raw, list) else [raw]


def table_names(record: dict[str, Any]) -> list[str]:
    return [str(table.get("table_name") or "") for table in tables_of(record) if table.get("table_name")]


def operation_family(record: dict[str, Any]) -> str:
    raw = record.get("type")
    head = raw[0] if isinstance(raw, list) and raw else str(raw or record.get("operation_family") or "")
    return head if head in MUTATIONS else "SELECT"


def column_names(table: dict[str, Any]) -> list[str]:
    info = table.get("table_info") or {}
    return [str(column["name"]) for column in info.get("columns") or [] if column.get("name")]


def render_schema(record: dict[str, Any]) -> str:
    """What the policy reads before it has run any SQL: names and headers.

    Rows stay out. The gold answer is often a cell value, and putting the table
    body in the opening observation would let a hook copy it.
    """
    parts: list[str] = []
    extra = str(record.get("add_description") or "").strip()
    if extra:
        parts.append(extra)
    evidence = str(record.get("evidence") or "").strip()
    if evidence:
        parts.append("Evidence: " + evidence)
    lines = ["Tables:"]
    for table in tables_of(record):
        name = table.get("table_name") or ""
        cols = table.get("table_info", {}).get("columns") or []
        specs = ", ".join(f"`{column['name']}` {column.get('type') or 'TEXT'}" for column in cols)
        lines.append(f"- `{name}` ({specs})" if specs else f"- `{name}`")
    if len(lines) > 1:
        parts.append("\n".join(lines))
    return "\n\n".join(parts).strip() or "No tables are defined for this question."


def quote_ident(name: str) -> str:
    return f"`{str(name).replace('`', '``')}`"


def init_statements(record: dict[str, Any]) -> list[tuple[str, tuple[Any, ...]]]:
    """CREATE TABLE + INSERT rows. Values stay bound, never interpolated."""
    statements: list[tuple[str, tuple[Any, ...]]] = []
    for table in tables_of(record):
        name = quote_ident(table["table_name"])
        columns = table.get("table_info", {}).get("columns") or []
        if not columns:
            continue
        col_sql = ", ".join(f"{quote_ident(column['name'])} TEXT" for column in columns)
        statements.append((f"CREATE TABLE IF NOT EXISTS {name} ({col_sql})", ()))
        rows = table.get("table_info", {}).get("rows") or []
        if not rows:
            continue
        col_list = ", ".join(quote_ident(column["name"]) for column in columns)
        placeholders = "(" + ",".join(["?"] * len(columns)) + ")"
        values_sql = ",".join([placeholders] * len(rows))
        data: list[Any] = []
        for row in rows:
            padded = list(row) + [""] * (len(columns) - len(row))
            data.extend(str(cell) if cell is not None else "" for cell in padded[: len(columns)])
        statements.append((f"INSERT INTO {name} ({col_list}) VALUES {values_sql}", tuple(data)))
    return statements


def mysql_placeholders(sql: str) -> str:
    """Turn sqlite `?` placeholders into MySQL `%s`."""
    return sql.replace("?", "%s")


def gold_sql(record: dict[str, Any]) -> str:
    raw = record.get("sql")
    if isinstance(raw, dict):
        query = str(raw.get("query") or "").strip()
        if query:
            return query
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    labels = record.get("label")
    if isinstance(labels, list) and labels:
        text = str(labels[0]).strip()
        if text.split(None, 1)[:1] and text.split(None, 1)[0].upper() in MUTATIONS | {"SELECT"}:
            return text
    return ""


def gold_label(record: dict[str, Any]) -> Any:
    return record.get("label")


def rewrite_sql_for_sqlite(sql: str) -> str:
    """A few AgentBench gold statements are MySQL-only; collection uses SQLite.

    Policy SQL is left alone -- a rewrite there would hide the mistakes the
    harness is supposed to fix. This is only for the gold sibling that produces
    a mutation hash.
    """
    text = sql.strip()
    text = re.sub(r"(?i)CAST\s*\((.+?)\s+AS\s+UNSIGNED\s*\)", r"CAST(\1 AS INTEGER)", text)
    converted = _insert_set_to_values(text)
    return converted or text


_INSERT_SET = re.compile(
    r"(?is)^\s*INSERT\s+INTO\s+(`[^`]+`|[^\s]+)\s+SET\s+(.+?)\s*;?\s*$"
)


def _insert_set_to_values(sql: str) -> str | None:
    match = _INSERT_SET.match(sql)
    if match is None:
        return None
    table, assignments = match.group(1), match.group(2)
    columns: list[str] = []
    values: list[str] = []
    for piece in _split_assignments(assignments):
        if "=" not in piece:
            return None
        column, value = piece.split("=", 1)
        columns.append(column.strip())
        values.append(value.strip())
    if not columns:
        return None
    return f"INSERT INTO {table} ({', '.join(columns)}) VALUES ({', '.join(values)})"


def _split_assignments(text: str) -> list[str]:
    parts: list[str] = []
    current: list[str] = []
    quote = ""
    for char in text:
        if quote:
            current.append(char)
            if char == quote:
                quote = ""
            continue
        if char in {'"', "'"}:
            quote = char
            current.append(char)
            continue
        if char == ",":
            piece = "".join(current).strip()
            if piece:
                parts.append(piece)
            current = []
            continue
        current.append(char)
    piece = "".join(current).strip()
    if piece:
        parts.append(piece)
    return parts


def table_hash(rows: list[tuple[Any, ...]]) -> str:
    """Mirror of AgentBench's MySQL `md5(group_concat(rowhash order by rowhash))`.

    Each row is `md5(CONCAT_WS(',', cells))[:5]`; the sorted 5-char hashes are
    comma-joined and hashed again. Used for INSERT/UPDATE/DELETE, where the
    committed answer string is ignored and the table state is the grade.
    """
    row_hashes = []
    for row in rows:
        cells = ",".join("" if cell is None else str(cell) for cell in row)
        row_hashes.append(hashlib.md5(cells.encode("utf-8")).hexdigest()[:5])
    combined = ",".join(sorted(row_hashes))
    return hashlib.md5(combined.encode("utf-8")).hexdigest()


def combined_table_hash(per_table: list[str]) -> str:
    return "_".join(sorted(per_table))


def format_result(rows: list[tuple[Any, ...]] | None, *, error: str | None = None) -> str:
    if error:
        text = error if error.lower().startswith("error") else f"Error: {error}"
    elif not rows:
        text = "[]"
    else:
        text = str(list(rows))
    if len(text) > RESULT_CHAR_LIMIT:
        return text[:RESULT_CHAR_LIMIT] + "[TRUNCATED]"
    return text


def compare_results(answer: Any, ground_truth: Any, query_type: str) -> bool:
    """AgentBench `DBResultProcessor.compare_results`, taking structured values."""
    try:
        processed_answer = _clean_answer(answer)
        processed_ground_truth = _clean_answer(ground_truth)
        if query_type in MUTATIONS:
            return processed_answer == processed_ground_truth
        if len(processed_answer) == 1 and len(processed_ground_truth) == 1:
            ans_val, gt_val = processed_answer[0], processed_ground_truth[0]
            if ans_val == "0" and gt_val == "0":
                return True
            if _is_float(ans_val) and _is_float(gt_val):
                return _float_equal(ans_val, gt_val)
            return ans_val == gt_val
        if all(_is_float(x) for x in processed_answer) and all(
            _is_float(x) for x in processed_ground_truth
        ):
            if len(processed_answer) != len(processed_ground_truth):
                return False
            matched = [False] * len(processed_ground_truth)
            for ans in processed_answer:
                for index, gt in enumerate(processed_ground_truth):
                    if not matched[index] and _float_equal(ans, gt):
                        matched[index] = True
                        break
                else:
                    return False
            return all(matched)
        return set(processed_answer) == set(processed_ground_truth)
    except Exception:
        return False


def _normalize_special_values(value: Any) -> str:
    if value is None:
        return "0"
    str_value = str(value).strip()
    if str_value.endswith("%"):
        str_value = str_value[:-1].strip()
    if "," in str_value and not str_value.startswith("[") and not str_value.endswith("]"):
        str_value = str_value.replace(",", "")
    special = {
        "none": "0",
        "null": "0",
        "undefined": "0",
        "nan": "0",
        "inf": "0",
        "infinity": "0",
        "-inf": "0",
        "-infinity": "0",
        "": "0",
    }
    return special.get(str_value.lower(), str_value)


def _clean_mysql_result(result: Any) -> list[str] | None:
    if not (isinstance(result, str) and result.startswith("[") and result.endswith("]")):
        return None
    try:
        parsed = ast_literal(result)
    except Exception:
        return None
    if isinstance(parsed, list) and parsed and all(isinstance(item, tuple) for item in parsed):
        cleaned = []
        for item in parsed:
            if len(item) == 1:
                cleaned.append(str(item[0]).strip().strip("'\""))
        return cleaned or None
    return None


def ast_literal(text: str) -> Any:
    """Parse a MySQL `str(rows)` dump. Literals only -- not `eval`."""
    return ast.literal_eval(text)


def _clean_answer(answer: Any) -> list[str]:
    if answer is None:
        return ["0"]
    mysql_result = _clean_mysql_result(answer)
    if mysql_result is not None:
        return [_normalize_special_values(item) for item in mysql_result]
    if isinstance(answer, str):
        text = answer.strip()
        if text.startswith("[") and text.endswith("]"):
            try:
                parsed = json.loads(text)
                if isinstance(parsed, list):
                    return [_normalize_special_values(_unwrap(item)) for item in parsed]
            except json.JSONDecodeError:
                try:
                    parsed = ast_literal(text)
                    if isinstance(parsed, list):
                        return [_normalize_special_values(_unwrap(item)) for item in parsed]
                except Exception:
                    inner = text[1:-1]
                    return [
                        _normalize_special_values(part.strip().strip("'\""))
                        for part in inner.split(",")
                        if part.strip()
                    ]
        return [_normalize_special_values(text.strip().strip("'\""))]
    if isinstance(answer, (list, tuple)):
        return [_normalize_special_values(_unwrap(item)) for item in answer]
    return [_normalize_special_values(str(answer).strip().strip("'\""))]


def _unwrap(item: Any) -> Any:
    if isinstance(item, tuple) and len(item) == 1:
        return item[0]
    return item


def _is_float(value: Any) -> bool:
    try:
        float(value)
        return True
    except (TypeError, ValueError):
        return False


def _float_equal(left: Any, right: Any, tol: float = 1e-2) -> bool:
    try:
        return abs(float(left) - float(right)) <= tol
    except (TypeError, ValueError):
        return False


__all__ = [
    "MUTATIONS",
    "RESULT_CHAR_LIMIT",
    "column_names",
    "combined_table_hash",
    "compare_results",
    "format_result",
    "gold_label",
    "gold_sql",
    "init_statements",
    "mysql_placeholders",
    "operation_family",
    "quote_ident",
    "render_schema",
    "rewrite_sql_for_sqlite",
    "table_hash",
    "table_names",
    "tables_of",
]

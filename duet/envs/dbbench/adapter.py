"""DBBench's half of the episode: `execute_sql[...]` / `commit_final_answer[...]`.

The official AgentBench worker speaks these as tool calls. The frozen policy
here is a text model, so the same two names become a bracket grammar in the
style of WebShop's `search[...]` / `click[...]`. The names stay official so a
demonstration written against the tool schema still parses.

There is a committing action -- `commit_final_answer` ends the episode -- so
this adapter keeps all five hook points, including `on_before_commit`.
"""

from __future__ import annotations

import json
import re
from typing import Any, Mapping, Sequence

from duet.envs.dbbench.types import PHASE_COMMITTED, PHASE_RESULT, PHASE_SCHEMA, Observation
from duet.harness.hooks import HOOK_NAMES
from duet.rollout.adapter import fit_text
from duet.rollout.trajectory import END_COMPLETED

ACTION_PROTOCOL = (
    "You are answering a question by operating a SQL database.\n"
    "Each turn, reply with exactly one action and nothing else. Two actions exist:\n"
    "  execute_sql[<SQL>]                  -- run one SQL statement\n"
    "  commit_final_answer[<JSON array>]   -- submit the answer and end the episode\n"
    "\n"
    "How the database works:\n"
    "* The opening observation lists table names and column headers. It does not\n"
    "  contain row data. To read rows you have to query them.\n"
    "* Only one SQL statement per `execute_sql`. The engine returns the raw result\n"
    "  or an error string; you have to interpret it yourself.\n"
    "* For a question that asks for values, `commit_final_answer` must be a JSON\n"
    "  array of strings, for example `commit_final_answer[\"Vienna\"]`.\n"
    "  Order does not matter; the grader compares the set of values.\n"
    "* For a question that asks you to change the database (insert, update or\n"
    "  delete), make the change with `execute_sql` and then commit. The committed\n"
    "  array can be anything; the grader looks at the table, not the array.\n"
    "* Do not commit until you are sure. A commit ends the episode.\n"
    "An action that is not one of the two forms above is ignored and still costs\n"
    "you one of your actions."
)

_CALL_HEAD = re.compile(r"(execute_sql|commit_final_answer)\s*\[", re.IGNORECASE)


def _take_brackets(text: str, open_at: int) -> tuple[str | None, int]:
    """Return (inner, end) for the `[...]` starting at `open_at`, nesting-aware."""
    if open_at >= len(text) or text[open_at] != "[":
        return None, open_at
    depth = 0
    quote = ""
    for index in range(open_at, len(text)):
        char = text[index]
        if quote:
            if char == quote and text[index - 1] != "\\":
                quote = ""
            continue
        if char in {'"', "'"}:
            quote = char
            continue
        if char == "[":
            depth += 1
        elif char == "]":
            depth -= 1
            if depth == 0:
                return text[open_at + 1 : index], index + 1
    return None, open_at


def parse_answers(raw: str) -> list[str]:
    """Accept a JSON array, a JSON string, or a bare value.

    Models write `commit_final_answer["Vienna"]` and
    `commit_final_answer["a", "b"]` as often as a proper `["Vienna"]`. The
    first is a JSON string; the second is not JSON at all until it is wrapped.
    """
    text = (raw or "").strip()
    if not text:
        return []
    candidates = [text]
    if not (text.startswith("[") and text.endswith("]")):
        candidates.append("[" + text + "]")
    for candidate in candidates:
        try:
            value = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(value, list):
            return [str(item) for item in value]
        return [str(value)]
    return [text.strip().strip("'\"")]


def parse_action(raw_response: str) -> str | None:
    """Pull a single canonical action out of a model response.

    The last well-formed call wins, for the same reason WebShop takes the last
    `search`/`click`: a response that reasons through candidates ends on its
    decision. Bracket matching is nesting-aware because a SQL literal can
    contain `]`.
    """
    last: tuple[str, str] | None = None
    for match in _CALL_HEAD.finditer(raw_response or ""):
        inner, _end = _take_brackets(raw_response, match.end() - 1)
        if inner is None or not inner.strip():
            continue
        last = (match.group(1).lower(), inner.strip())
    if last is None:
        return None
    kind, inner = last
    if kind == "execute_sql":
        return f"execute_sql[{inner}]" if inner else None
    answers = parse_answers(inner)
    if not answers:
        return None
    return f"commit_final_answer[{json.dumps(answers, ensure_ascii=False)}]"


def split_action(action: str) -> tuple[str | None, str | None]:
    match = _CALL_HEAD.match(action or "")
    if match is None:
        return None, None
    inner, end = _take_brackets(action, match.end() - 1)
    if inner is None or end != len(action):
        return None, None
    return match.group(1).lower(), inner


def action_type(action: str | None) -> str | None:
    kind, _inner = split_action(action or "")
    return kind


def is_commit(action: str) -> bool:
    return action_type(action) == "commit_final_answer"


def commit_answers(action: str) -> list[str]:
    kind, inner = split_action(action)
    if kind != "commit_final_answer" or inner is None:
        return []
    return parse_answers(inner)


def sql_of(action: str) -> str:
    kind, inner = split_action(action)
    if kind != "execute_sql" or inner is None:
        return ""
    return inner


class DBBenchAdapter:
    """Binds the state machine to DBBench's two-action grammar."""

    name = "dbbench"
    action_protocol = ACTION_PROTOCOL
    hook_names = HOOK_NAMES
    unparseable_message = (
        "That was not a valid action. Reply with exactly one action, either "
        "execute_sql[<SQL>] or commit_final_answer[<JSON array>]."
    )
    terminal_end_reason = END_COMPLETED
    binary_reward = True
    signal_counters = ("queries", "commits")
    signal_flags = ("queried_before_commit",)

    def instruction_line(self, instruction_text: str) -> str:
        return f"Question: {instruction_text}"

    def observation_of(self, payload: Any) -> Observation:
        return payload.observation

    def parse_action(self, raw_response: str) -> str | None:
        return parse_action(raw_response)

    def action_type(self, action: str | None) -> str | None:
        return action_type(action)

    def is_commit(self, action: str) -> bool:
        return is_commit(action)

    def is_admissible(self, action: str, observation: Observation | None) -> bool:
        if observation is None or observation.phase == PHASE_COMMITTED:
            return False
        kind = action_type(action)
        if kind == "execute_sql":
            return bool(sql_of(action))
        if kind == "commit_final_answer":
            return bool(commit_answers(action))
        return False

    def action_context(self, action: str, observation: Observation | None) -> dict[str, Any]:
        kind = action_type(action)
        return {
            "raw": action,
            "type": kind,
            "statement": sql_of(action) if kind == "execute_sql" else None,
            "answers": commit_answers(action) if kind == "commit_final_answer" else None,
            "is_commit": is_commit(action),
            "is_recognised": self.is_admissible(action, observation),
        }

    def observation_text(self, observation: Observation | None, *, max_chars: int | None = None) -> str:
        text = observation.text if observation is not None else ""
        return fit_text(text, max_chars)

    def observation_kind(self, observation: Observation | None) -> str:
        return observation.phase if observation is not None else ""

    def observation_context(self, observation: Observation) -> dict[str, Any]:
        return {
            "text": observation.text,
            "phase": observation.phase,
            "tables": list(observation.tables),
            "had_error": observation.had_error,
            "row_count": observation.row_count,
        }

    def history_context(self, kinds: Sequence[str]) -> Mapping[str, Any]:
        return {"phases": list(kinds)}

    def trajectory_signals(self, turns: Sequence[Any]) -> Mapping[str, Any]:
        """Where the episode's budget went, in the terms this task fails in.

        `queried_before_commit` is DBBench's analogue of reaching a product page:
        a SELECT that is committed from the schema alone, or a mutation that is
        committed without running SQL, failed at looking rather than at answering.
        """
        queries = sum(1 for turn in turns if turn.action_type == "execute_sql")
        commits = sum(1 for turn in turns if turn.action_type == "commit_final_answer")
        queried_first = False
        for turn in turns:
            if turn.action_type == "execute_sql" and turn.action_recognised:
                queried_first = True
            if turn.action_type == "commit_final_answer":
                break
        return {
            "queries": queries,
            "commits": commits,
            "phases_visited": sorted({turn.page_type for turn in turns if turn.page_type}),
            "queried_before_commit": queried_first,
        }

    def is_terminal(self, observation: Observation | None) -> bool:
        return observation is not None and observation.phase == PHASE_COMMITTED

    def is_success(self, reward: float) -> bool:
        return reward >= 1.0


__all__ = [
    "ACTION_PROTOCOL",
    "DBBenchAdapter",
    "action_type",
    "commit_answers",
    "is_commit",
    "parse_action",
    "parse_answers",
    "split_action",
    "sql_of",
]

"""Compile and run editor-authored hook bodies under a restricted Python subset.

A hook is a small synchronous function `def hook(ctx, nb)` plus a few helpers.
This is not a plugin system: imports, attribute escapes, dunder access, loops
without bound, and unsafe builtins are rejected before the code ever executes,
and every runtime failure is downgraded to "no effect" so a bad patch degrades
the harness instead of killing the episode.

Two budgets bound execution. A line-count trace works in any thread and is the
one that always applies. A SIGALRM wall-clock timer is layered on top when the
hook happens to run on the main thread, which is the case for the episode driver
(single-threaded asyncio, and hooks never await, so at most one timer is ever
armed). The residual gap is a pathological single expression such as
`sum(range(10**9))`, which the line trace cannot interrupt; integer literals are
therefore capped, and `while` is rejected outright.
"""

from __future__ import annotations

import ast
import copy
import math
import re
import signal
import sys
import threading
import time
from difflib import SequenceMatcher
from types import FrameType
from typing import Any, Callable

from duet.harness.hooks import HOOK_NAMES, normalise_effect


class HookCompileError(ValueError):
    """The hook source is rejected; the patch carrying it is illegal."""


class _HookBudgetExceeded(BaseException):
    """Raised inside the trace to unwind a hook that overran its budget."""


HookFn = Callable[[dict[str, Any], dict[str, Any]], Any]

SAFE_BUILTIN_NAMES = frozenset(
    {
        "abs", "all", "any", "bool", "dict", "divmod", "enumerate", "Exception",
        "filter", "float", "int", "isinstance", "len", "list", "max", "min",
        "range", "repr", "reversed", "round", "set", "sorted", "str", "sum",
        "tuple", "zip",
    }
)
FORBIDDEN_NAMES = frozenset(
    {
        "breakpoint", "classmethod", "compile", "delattr", "dir", "eval", "exec",
        "exit", "getattr", "globals", "hasattr", "help", "input", "locals",
        "memoryview", "object", "open", "print", "property", "quit", "setattr",
        "staticmethod", "super", "type", "vars", "__import__",
    }
)
FORBIDDEN_NODES = (
    ast.AsyncFunctionDef,
    ast.AsyncFor,
    ast.AsyncWith,
    ast.Await,
    ast.ClassDef,
    ast.Delete,
    ast.Global,
    ast.Import,
    ast.ImportFrom,
    ast.Lambda,
    ast.Nonlocal,
    ast.Raise,
    ast.While,
    ast.With,
    ast.Yield,
    ast.YieldFrom,
)
#: Modules a hook may read. No I/O, no reflection, no randomness (hooks must be
#: deterministic so a patch's measured gain is reproducible).
SAFE_MODULES = {"math": math, "re": re, "SequenceMatcher": SequenceMatcher}

MAX_SOURCE_CHARS = 8000
MAX_AST_NODES = 1200
MAX_STRING_LITERAL_CHARS = 700
MAX_HELPERS = 5
MAX_INT_LITERAL = 1_000_000

DEFAULT_TIME_BUDGET_S = 0.05
DEFAULT_LINE_BUDGET = 2000

#: A WebShop product id. A hook containing one has memorised a specific answer
#: rather than expressed a policy, which is the harness equivalent of leaking
#: gold, so it is rejected at compile time.
ASIN_LITERAL_RE = re.compile(r"\bB0[A-Z0-9]{8}\b")


class _AttrDict(dict):
    """Dict that also allows read-style attribute access, for terser hooks."""

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc


def _to_attrdict(value: Any) -> Any:
    if isinstance(value, dict):
        return _AttrDict({key: _to_attrdict(item) for key, item in value.items()})
    if isinstance(value, list):
        return [_to_attrdict(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_to_attrdict(item) for item in value)
    return value


def compile_hook(source: str) -> HookFn:
    """Validate and compile a hook body, or raise HookCompileError."""
    if not isinstance(source, str) or not source.strip():
        raise HookCompileError("hook code must be a non-empty string")
    if len(source) > MAX_SOURCE_CHARS:
        raise HookCompileError(f"hook code exceeds {MAX_SOURCE_CHARS} characters")
    if ASIN_LITERAL_RE.search(source):
        raise HookCompileError("hook code must not hard-code a product id")

    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise HookCompileError(f"hook code has invalid syntax: {exc}") from exc

    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    if len(functions) != len(tree.body):
        raise HookCompileError("hook code may contain only top-level function definitions")
    entries = [node for node in functions if node.name == "hook"]
    if len(entries) != 1:
        raise HookCompileError("hook code must define exactly one top-level function named hook")
    helpers = [node for node in functions if node.name != "hook"]
    if len(helpers) > MAX_HELPERS:
        raise HookCompileError(f"hook code may define at most {MAX_HELPERS} helper functions")

    _check_signature(entries[0], is_entry=True)
    seen: set[str] = set()
    for helper in helpers:
        name = helper.name
        if name.startswith("_") or name in FORBIDDEN_NAMES:
            raise HookCompileError(f"helper function uses forbidden name: {name}")
        if name in SAFE_BUILTIN_NAMES or name in SAFE_MODULES:
            raise HookCompileError(f"helper function shadows reserved name: {name}")
        if name in seen:
            raise HookCompileError(f"duplicate helper function: {name}")
        seen.add(name)
        _check_signature(helper, is_entry=False)

    nodes = list(ast.walk(tree))
    if len(nodes) > MAX_AST_NODES:
        raise HookCompileError(f"hook AST exceeds {MAX_AST_NODES} nodes")
    top_level = {id(node) for node in functions}
    for node in nodes:
        if isinstance(node, FORBIDDEN_NODES):
            raise HookCompileError(f"hook uses forbidden syntax: {type(node).__name__}")
        if isinstance(node, ast.FunctionDef) and id(node) not in top_level:
            raise HookCompileError("nested functions are not allowed")
        if isinstance(node, ast.Try):
            _check_try(node)
        if isinstance(node, ast.Name) and (node.id.startswith("_") or node.id in FORBIDDEN_NAMES):
            raise HookCompileError(f"hook uses forbidden name: {node.id}")
        if isinstance(node, ast.Attribute) and (node.attr.startswith("_") or node.attr in FORBIDDEN_NAMES):
            raise HookCompileError(f"hook uses forbidden attribute: {node.attr}")
        if isinstance(node, ast.Constant):
            if isinstance(node.value, str) and len(node.value) > MAX_STRING_LITERAL_CHARS:
                raise HookCompileError("hook string literal is too long")
            if isinstance(node.value, int) and not isinstance(node.value, bool):
                if abs(node.value) > MAX_INT_LITERAL:
                    raise HookCompileError(f"integer literal exceeds {MAX_INT_LITERAL}")

    builtins_map = (
        __builtins__ if isinstance(__builtins__, dict) else vars(__builtins__)  # type: ignore[arg-type]
    )
    namespace: dict[str, Any] = {
        "__builtins__": {name: builtins_map[name] for name in SAFE_BUILTIN_NAMES if name in builtins_map},
        **SAFE_MODULES,
    }
    try:
        exec(compile(tree, "<duet_hook>", "exec"), namespace)  # noqa: S102 - sandboxed above
    except Exception as exc:
        raise HookCompileError(f"hook failed to compile: {exc}") from exc
    hook = namespace.get("hook")
    if not callable(hook):
        raise HookCompileError("compiled hook is not callable")
    return hook  # type: ignore[return-value]


def _check_signature(func: ast.FunctionDef, *, is_entry: bool) -> None:
    if func.decorator_list:
        raise HookCompileError("decorators are not allowed")
    if func.returns is not None:
        raise HookCompileError("return annotations are not allowed")
    args = func.args
    if is_entry:
        if (
            args.posonlyargs
            or args.vararg
            or args.kwonlyargs
            or args.kw_defaults
            or args.kwarg
            or args.defaults
        ):
            raise HookCompileError("hook signature may use only plain positional arguments")
        if [arg.arg for arg in args.args] != ["ctx", "nb"]:
            raise HookCompileError("hook signature must be exactly hook(ctx, nb)")
    every = [*args.posonlyargs, *args.args, *args.kwonlyargs]
    if args.vararg is not None:
        every.append(args.vararg)
    if args.kwarg is not None:
        every.append(args.kwarg)
    names: set[str] = set()
    for arg in every:
        if arg.arg in names:
            raise HookCompileError(f"duplicate argument name: {arg.arg}")
        names.add(arg.arg)
        if arg.arg.startswith("_") or arg.arg in FORBIDDEN_NAMES:
            raise HookCompileError(f"argument uses forbidden name: {arg.arg}")
        if arg.annotation is not None:
            raise HookCompileError("argument annotations are not allowed")
    if is_entry:
        return
    for default in [*args.defaults, *[d for d in args.kw_defaults if d is not None]]:
        if not isinstance(default, ast.Constant) or not isinstance(
            default.value, (str, int, float, bool, type(None))
        ):
            raise HookCompileError("helper defaults may only be simple scalar constants")


def _check_try(node: ast.Try) -> None:
    if node.orelse or node.finalbody:
        raise HookCompileError("try/except may not use else or finally")
    if not node.handlers:
        raise HookCompileError("try must catch Exception explicitly")
    for handler in node.handlers:
        if not isinstance(handler.type, ast.Name) or handler.type.id != "Exception":
            raise HookCompileError("try/except may only use `except Exception`")
        if handler.name and (handler.name.startswith("_") or handler.name in FORBIDDEN_NAMES):
            raise HookCompileError(f"exception alias uses forbidden name: {handler.name}")


class HookExecution:
    """Outcome of one hook invocation, including what it cost."""

    __slots__ = ("effect", "elapsed_ms", "failure")

    def __init__(self, effect: dict[str, Any] | None, elapsed_ms: float, failure: str | None) -> None:
        self.effect = effect
        self.elapsed_ms = elapsed_ms
        #: None on success, otherwise "timeout" | "error" | "rejected".
        self.failure = failure


def run_hook(
    fn: HookFn,
    hook: str,
    ctx: dict[str, Any],
    nb: dict[str, Any],
    *,
    time_budget_s: float = DEFAULT_TIME_BUDGET_S,
    line_budget: int = DEFAULT_LINE_BUDGET,
) -> HookExecution:
    """Run a compiled hook and normalise its return value into an effect."""
    if hook not in HOOK_NAMES:
        return HookExecution(None, 0.0, "rejected")

    # The hook sees a deep copy, so mutating ctx cannot leak back into the
    # episode's own state; `nb` is passed through by reference on purpose, as it
    # is the sanctioned cross-hook scratch space.
    view = _to_attrdict(copy.deepcopy(ctx))

    deadline = time.monotonic() + max(0.001, time_budget_s)
    lines = 0

    def trace(frame: FrameType, event: str, arg: Any) -> Any:
        nonlocal lines
        if event == "line":
            lines += 1
            # Checking the clock on every line would dominate the runtime of a
            # small hook, so sample it.
            if lines > line_budget or (lines % 64 == 0 and time.monotonic() > deadline):
                raise _HookBudgetExceeded
        return trace

    use_signal = threading.current_thread() is threading.main_thread() and hasattr(signal, "setitimer")
    previous_handler = None
    started = time.perf_counter()
    try:
        if use_signal:
            previous_handler = signal.getsignal(signal.SIGALRM)
            signal.signal(signal.SIGALRM, _raise_budget_exceeded)
            signal.setitimer(signal.ITIMER_REAL, max(0.001, time_budget_s))
        previous_trace = sys.gettrace()
        sys.settrace(trace)
        try:
            result = fn(view, nb)
        finally:
            sys.settrace(previous_trace)
    except _HookBudgetExceeded:
        return HookExecution(None, (time.perf_counter() - started) * 1000, "timeout")
    except Exception:
        return HookExecution(None, (time.perf_counter() - started) * 1000, "error")
    finally:
        if use_signal:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
            if previous_handler is not None:
                signal.signal(signal.SIGALRM, previous_handler)

    elapsed_ms = (time.perf_counter() - started) * 1000
    effect = normalise_effect(hook, result)
    if effect is None and result is not None:
        return HookExecution(None, elapsed_ms, "rejected")
    return HookExecution(effect, elapsed_ms, None)


def _raise_budget_exceeded(_signum: int, _frame: FrameType | None) -> None:
    raise _HookBudgetExceeded

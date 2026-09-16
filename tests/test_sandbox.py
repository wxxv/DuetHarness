"""The sandbox must reject escapes at compile time and survive them at runtime."""

from __future__ import annotations

import pytest

from duet.harness.hooks import HOOK_ON_BEFORE_ACTION, HOOK_ON_EPISODE_START
from duet.harness.sandbox import HookCompileError, compile_hook, run_hook

GOOD = '''
def hook(ctx, nb):
    return {"kind": "inject_guidance", "message": "read the instruction first"}
'''


def _ctx(hook: str) -> dict:
    return {"hook": hook, "history": {"turn": 0}, "budget": {"steps_left": 5}}


def test_compiles_and_returns_effect():
    fn = compile_hook(GOOD)
    execution = run_hook(fn, HOOK_ON_EPISODE_START, _ctx(HOOK_ON_EPISODE_START), {})
    assert execution.failure is None
    assert execution.effect == {"kind": "inject_guidance", "message": "read the instruction first"}


@pytest.mark.parametrize(
    ("label", "source"),
    [
        ("import", "import os\ndef hook(ctx, nb):\n    return None\n"),
        ("import inside hook", "def hook(ctx, nb):\n    import os\n    return None\n"),
        ("open", "def hook(ctx, nb):\n    return open('/etc/passwd').read()\n"),
        ("eval", "def hook(ctx, nb):\n    return eval('1+1')\n"),
        ("exec", "def hook(ctx, nb):\n    exec('x=1')\n    return None\n"),
        ("dunder attribute", "def hook(ctx, nb):\n    return ctx.__class__\n"),
        ("dunder name", "def hook(ctx, nb):\n    return __import__('os')\n"),
        ("getattr escape", "def hook(ctx, nb):\n    return getattr(ctx, 'x')\n"),
        ("while loop", "def hook(ctx, nb):\n    while True:\n        pass\n"),
        ("class definition", "class C:\n    pass\ndef hook(ctx, nb):\n    return None\n"),
        ("lambda", "def hook(ctx, nb):\n    f = lambda x: x\n    return f(1)\n"),
        ("raise", "def hook(ctx, nb):\n    raise ValueError('x')\n"),
        ("with", "def hook(ctx, nb):\n    with ctx as c:\n        return None\n"),
        ("nested function", "def hook(ctx, nb):\n    def inner():\n        return 1\n    return inner()\n"),
        ("wrong signature", "def hook(ctx):\n    return None\n"),
        ("no hook", "def helper(a):\n    return a\n"),
        ("two hooks", "def hook(ctx, nb):\n    return None\ndef hook(ctx, nb):\n    return None\n"),
        ("module level statement", "x = 1\ndef hook(ctx, nb):\n    return None\n"),
        ("syntax error", "def hook(ctx, nb)\n    return None\n"),
        ("empty", "   "),
        ("bare except", "def hook(ctx, nb):\n    try:\n        return None\n    except:\n        return None\n"),
        (
            "except with finally",
            "def hook(ctx, nb):\n    try:\n        return None\n    except Exception:\n        return None\n    finally:\n        pass\n",
        ),
        ("huge int literal", "def hook(ctx, nb):\n    return sum(range(9999999))\n"),
        ("hardcoded asin", "def hook(ctx, nb):\n    return {'kind': 'normalize_action', 'action': 'click[B09ABCD001]'}\n"),
        ("print", "def hook(ctx, nb):\n    print('x')\n    return None\n"),
    ],
)
def test_rejects_escape_attempts(label, source):
    with pytest.raises(HookCompileError):
        compile_hook(source)


def test_rejects_oversized_source():
    with pytest.raises(HookCompileError):
        compile_hook("def hook(ctx, nb):\n    return None\n" + "# pad\n" * 3000)


def test_rejects_too_many_helpers():
    helpers = "".join(f"def h{i}(a):\n    return a\n" for i in range(6))
    with pytest.raises(HookCompileError):
        compile_hook(helpers + "def hook(ctx, nb):\n    return None\n")


def test_allows_bounded_helpers_and_safe_modules():
    source = '''
def budget(text):
    found = re.search(r"(\\d+\\.\\d\\d) dollars", text)
    return float(found.group(1)) if found else math.inf

def hook(ctx, nb):
    nb["cap"] = budget(ctx["task"]["instruction_text"])
    return {"kind": "inject_guidance", "message": "cap is " + str(nb["cap"])}
'''
    fn = compile_hook(source)
    notebook: dict = {}
    execution = run_hook(
        fn,
        HOOK_ON_EPISODE_START,
        {"task": {"instruction_text": "price lower than 80.00 dollars"}},
        notebook,
    )
    assert execution.failure is None
    assert notebook["cap"] == 80.0


def test_runtime_exception_becomes_no_effect():
    fn = compile_hook("def hook(ctx, nb):\n    return ctx['missing']['deeper']\n")
    execution = run_hook(fn, HOOK_ON_EPISODE_START, _ctx(HOOK_ON_EPISODE_START), {})
    assert execution.effect is None
    assert execution.failure == "error"


def test_runaway_loop_is_cut_off_by_the_line_budget():
    # `for` over a bounded range is legal, so the guard has to be the line
    # budget rather than a syntax rule.
    fn = compile_hook(
        "def hook(ctx, nb):\n"
        "    total = 0\n"
        "    for i in range(1000000):\n"
        "        total = total + i\n"
        "    return {'kind': 'inject_guidance', 'message': str(total)}\n"
    )
    execution = run_hook(fn, HOOK_ON_EPISODE_START, _ctx(HOOK_ON_EPISODE_START), {}, line_budget=500)
    assert execution.effect is None
    assert execution.failure == "timeout"


def test_effect_from_wrong_hook_is_rejected():
    # `normalize_action` is legal for on_before_action but not at episode start.
    fn = compile_hook("def hook(ctx, nb):\n    return {'kind': 'normalize_action', 'action': 'search[table]'}\n")
    assert run_hook(fn, HOOK_ON_EPISODE_START, _ctx(HOOK_ON_EPISODE_START), {}).failure == "rejected"
    assert run_hook(fn, HOOK_ON_BEFORE_ACTION, _ctx(HOOK_ON_BEFORE_ACTION), {}).effect == {
        "kind": "normalize_action",
        "action": "search[table]",
    }


def test_hook_cannot_mutate_the_episode_context():
    fn = compile_hook(
        "def hook(ctx, nb):\n"
        "    ctx['budget']['steps_left'] = 999\n"
        "    return {'kind': 'inject_guidance', 'message': 'x'}\n"
    )
    ctx = _ctx(HOOK_ON_EPISODE_START)
    run_hook(fn, HOOK_ON_EPISODE_START, ctx, {})
    assert ctx["budget"]["steps_left"] == 5


def test_notebook_persists_across_invocations():
    fn = compile_hook(
        "def hook(ctx, nb):\n"
        "    nb['seen'] = nb.get('seen', 0) + 1\n"
        "    return {'kind': 'inject_guidance', 'message': 'seen ' + str(nb['seen'])}\n"
    )
    notebook: dict = {}
    for _ in range(3):
        run_hook(fn, HOOK_ON_EPISODE_START, _ctx(HOOK_ON_EPISODE_START), notebook)
    assert notebook["seen"] == 3

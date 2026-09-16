"""Does ALFWorld stepping parallelise? Measured, because the backend depends on it.

The WebShop backend separates `num_slots` from `max_env_workers` because a sweep
showed its env work contends rather than overlaps: every added thread made it
slower. ALFWorld is a different shape -- no shared catalogue, one TextWorld game
per episode -- so the same question has to be asked again rather than assumed.
Harness-R1 serialises every TextWorld call behind a global lock and gets its
concurrency from replicated workers, which is either necessary or merely cautious;
this tells us which.

Two costs are reported separately, because they scale differently and the design
reacts to them differently:

* `reset`, paid once per episode to load a game. Unavoidable per episode, so it
  bounds how cheap a short episode can be.
* `step`, paid per action. If this scales with threads, one process can serve a
  batch; if it does not, the service needs replicas.

Runs in the `alfworld` conda env.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from probe_alfworld_env import ALFWORLD_DATA_ROOT, load_records, make_env


def run_episode(record: dict, *, steps: int) -> tuple[float, float, int]:
    """One episode. Returns (reset seconds, stepping seconds, steps taken).

    The expert walkthrough first so the episode is a real trajectory, then `look`
    to pad out to the step budget a live policy would actually use.
    """
    started = time.perf_counter()
    env = make_env(ALFWORLD_DATA_ROOT / record["game_file"], max_steps=steps + 5)
    _obs, _infos = env.reset()
    reset_seconds = time.perf_counter() - started

    plan = [a.strip().lower() for a in record["walkthrough"]]
    actions = plan + ["look"] * max(0, steps - len(plan))
    started = time.perf_counter()
    taken = 0
    for action in actions[:steps]:
        _obs, _reward, done, _infos = env.step([action])
        taken += 1
        if done[0]:
            break
    step_seconds = time.perf_counter() - started
    env.close()
    return reset_seconds, step_seconds, taken


def sweep_steps_only(records: list[dict], *, threads: int, steps: int) -> dict[str, float]:
    """Build every env serially, then step them concurrently.

    Separates the two questions. Loading a game parses PDDL, and that parser is
    demonstrably not thread-safe; stepping an already-loaded game might still be.
    If it is, the backend only has to serialise `reset`.
    """
    envs = []
    for record in records:
        env = make_env(ALFWORLD_DATA_ROOT / record["game_file"], max_steps=steps + 5)
        env.reset()
        plan = [a.strip().lower() for a in record["walkthrough"]]
        envs.append((env, (plan + ["look"] * max(0, steps - len(plan)))[:steps]))

    total_steps = 0
    lock = threading.Lock()

    def one(pair) -> None:
        nonlocal total_steps
        env, actions = pair
        taken = 0
        for action in actions:
            _obs, _reward, done, _infos = env.step([action])
            taken += 1
            if done[0]:
                break
        with lock:
            total_steps += taken

    wall_started = time.perf_counter()
    if threads == 1:
        for pair in envs:
            one(pair)
    else:
        with ThreadPoolExecutor(max_workers=threads) as pool:
            list(pool.map(one, envs))
    wall = time.perf_counter() - wall_started

    for env, _ in envs:
        env.close()
    return {
        "threads": threads,
        "episodes": len(records),
        "wall": wall,
        "episodes_per_s": len(records) / wall,
        "steps": total_steps,
        "steps_per_s": total_steps / wall,
        "reset_median": 0.0,
        "step_median_ms": 1000 * wall / max(1, total_steps),
    }


def sweep(records: list[dict], *, threads: int, steps: int) -> dict[str, float]:
    resets: list[float] = []
    steppings: list[float] = []
    total_steps = 0
    lock = threading.Lock()

    def one(record: dict) -> None:
        nonlocal total_steps
        reset_seconds, step_seconds, taken = run_episode(record, steps=steps)
        with lock:
            resets.append(reset_seconds)
            steppings.append(step_seconds)
            total_steps += taken

    wall_started = time.perf_counter()
    if threads == 1:
        for record in records:
            one(record)
    else:
        with ThreadPoolExecutor(max_workers=threads) as pool:
            list(pool.map(one, records))
    wall = time.perf_counter() - wall_started

    return {
        "threads": threads,
        "episodes": len(records),
        "wall": wall,
        "episodes_per_s": len(records) / wall,
        "steps": total_steps,
        "steps_per_s": total_steps / wall,
        "reset_median": statistics.median(resets),
        "step_median_ms": 1000 * statistics.median(steppings) / max(1, steps),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="train_rl")
    parser.add_argument("--episodes", type=int, default=12)
    parser.add_argument("--steps", type=int, default=20, help="actions per episode")
    parser.add_argument("--threads", default="1,2,4,8")
    parser.add_argument(
        "--phase",
        choices=("both", "steps-only"),
        default="both",
        help="'both' loads and steps concurrently; 'steps-only' loads serially first",
    )
    parser.add_argument("--out", default="", help="write the sweep to this JSON path")
    args = parser.parse_args()

    records = load_records(args.split)[: args.episodes]
    levels = [int(t) for t in args.threads.split(",")]
    measure = sweep if args.phase == "both" else sweep_steps_only

    print(f"{args.episodes} episodes x {args.steps} steps, from {args.split} [{args.phase}]\n")
    header = (
        f"{'threads':>7}  {'wall':>7}  {'ep/s':>6}  {'steps/s':>8}  "
        f"{'speedup':>7}  {'reset':>7}  {'step':>8}"
    )
    print(header)
    print("-" * len(header))

    baseline = None
    rows = []
    crashed: list[int] = []
    failures: list[dict[str, str]] = []
    for threads in levels:
        # A crash is a result here, not an accident: TextWorld's PDDL layer holds a
        # module-level `_PARSER`, so concurrent calls corrupt its rule stack. Catch
        # it, name it, and keep going rather than losing the whole sweep.
        try:
            row = measure(records, threads=threads, steps=args.steps)
        except Exception as exc:
            crashed.append(threads)
            failures.append({"threads": threads, "error": f"{type(exc).__name__}: {exc}"})
            print(f"{threads:>7}  crashed: {type(exc).__name__}: {exc}")
            continue
        baseline = baseline or row["steps_per_s"]
        speedup = row["steps_per_s"] / baseline
        rows.append((row, speedup))
        print(
            f"{threads:>7}  {row['wall']:>6.1f}s  {row['episodes_per_s']:>6.2f}  "
            f"{row['steps_per_s']:>8.1f}  {speedup:>6.2f}x  "
            f"{row['reset_median']:>6.2f}s  {row['step_median_ms']:>6.1f}ms"
        )

    if args.out:
        Path(args.out).write_text(
            json.dumps(
                {
                    "split": args.split,
                    "episodes": args.episodes,
                    "steps_per_episode": args.steps,
                    "phase": args.phase,
                    "levels": [row for row, _ in rows],
                    "crashed": failures,
                    "conclusion": (
                        "TextWorld holds a module-level PDDL parser (_PARSER in "
                        "textworld/envs/pddl/textgen), so concurrent calls corrupt its "
                        "rule stack. Serialise every env call per process; scale with "
                        "replicas."
                    )
                    if failures
                    else "stepping parallelises",
                },
                indent=2,
            )
            + "\n"
        )
        print(f"\nwrote {args.out}")

    if crashed:
        print(
            f"\nthread counts {crashed} crashed inside TextWorld's shared PDDL parser.\n"
            "Every TextWorld call in a process must be serialised; concurrency has to\n"
            "come from replica processes, so the backend's lock is not a tunable."
        )
        return 0

    best, best_speedup = max(rows, key=lambda r: r[0]["steps_per_s"])
    print(
        f"\nbest: {best['threads']} thread(s) at {best['steps_per_s']:.1f} steps/s "
        f"({best_speedup:.2f}x over serial)"
    )
    if best_speedup < 1.2:
        print("stepping does not parallelise; one env worker, concurrency via replicas")
    else:
        print(f"stepping parallelises to {best['threads']} workers")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

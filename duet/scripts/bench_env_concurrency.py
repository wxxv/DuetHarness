"""Measure how far WebShop episodes actually overlap inside one process.

Talks to `WebShopBackend` directly rather than over HTTP so the numbers
isolate the question that decides the deployment shape:
how much of a WebShop step is GIL-bound Python (Jinja rendering, BeautifulSoup
parsing) versus a Lucene call that releases the GIL. If threads scale, one
process with N slots is enough; if they plateau early, the fallback is M
processes at ~14GB each.

    python -m duet.scripts.bench_env_concurrency --slots 8 --episodes 32
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from duet.envs.webshop.backend import WebShopBackend
from duet.envs.webshop.tasks import load_split


def scripted_episode(backend: WebShopBackend, goal_index: int, instruction: str) -> dict[str, object]:
    """A fixed search / click / buy episode, so timings measure the env only."""
    started = time.time()
    handle = backend.open_session(goal_index)
    session_id = handle["session_id"]
    steps = 0
    reward = 0.0
    try:
        query = " ".join(instruction.split()[:8])
        outcome = backend.step(session_id, f"search[{query}]")
        steps += 1
        asins = [c for c in outcome["page"]["clickables"] if c.startswith("b0")]
        if asins:
            outcome = backend.step(session_id, f"click[{asins[0]}]")
            steps += 1
            if not outcome["done"]:
                outcome = backend.step(session_id, "click[buy now]")
                steps += 1
                reward = outcome["reward"]
    finally:
        backend.close_session(session_id)
    return {"goal_index": goal_index, "steps": steps, "reward": reward, "seconds": time.time() - started}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slots", type=int, default=8)
    parser.add_argument("--episodes", type=int, default=32)
    parser.add_argument("--split", default="dev")
    parser.add_argument(
        "--concurrency",
        type=int,
        nargs="+",
        default=None,
        help="levels to sweep; defaults to 1,2,4,... up to --slots",
    )
    parser.add_argument("--num-products", type=int, default=None)
    parser.add_argument(
        "--env-workers",
        type=int,
        default=None,
        help="cap on concurrent env calls; default lets every thread through so "
        "the sweep measures raw contention rather than the shipped cap",
    )
    parser.add_argument("--out", default=None, help="write the sweep to this JSON file")
    args = parser.parse_args()

    levels = args.concurrency
    if levels is None:
        levels = []
        level = 1
        while level <= args.slots:
            levels.append(level)
            level *= 2

    tasks = load_split(args.split)[: args.episodes]
    print(f"booting backend with {args.slots} slots ...", flush=True)
    backend = WebShopBackend(
        num_slots=args.slots,
        num_products=args.num_products,
        max_env_workers=args.env_workers or args.slots,
    )
    print(json.dumps(backend.health(), indent=2), flush=True)

    # One warm pass: the first search pays Lucene's lazy index open and Jinja's
    # template compilation, which would otherwise land entirely on level 1.
    scripted_episode(backend, tasks[0].goal_index, tasks[0].instruction_text)

    rows = []
    for level in levels:
        start = time.time()
        with ThreadPoolExecutor(max_workers=level) as pool:
            results = list(
                pool.map(
                    lambda t: scripted_episode(backend, t.goal_index, t.instruction_text),
                    tasks,
                )
            )
        wall = time.time() - start
        total_steps = sum(int(r["steps"]) for r in results)
        rows.append(
            {
                "concurrency": level,
                "episodes": len(results),
                "wall_seconds": round(wall, 2),
                "episodes_per_min": round(60 * len(results) / wall, 1),
                "steps_per_second": round(total_steps / wall, 2),
                "mean_episode_seconds": round(sum(float(r["seconds"]) for r in results) / len(results), 2),
                "mean_reward": round(sum(float(r["reward"]) for r in results) / len(results), 4),
            }
        )
        print(json.dumps(rows[-1]), flush=True)

    base = rows[0]["episodes_per_min"]
    print("\nconcurrency  ep/min  speedup  steps/s  mean_ep_s")
    for row in rows:
        row["speedup_vs_serial"] = round(float(row["episodes_per_min"]) / float(base), 2)
        print(
            f"{row['concurrency']:>11}  {row['episodes_per_min']:>6}  "
            f"{row['speedup_vs_serial']:>7.2f}  {row['steps_per_second']:>7}  "
            f"{row['mean_episode_seconds']:>9}"
        )
    health = backend.health()
    print(json.dumps(health, indent=2))

    best = max(rows, key=lambda r: float(r["episodes_per_min"]))
    print(
        f"\npeak at concurrency {best['concurrency']} "
        f"({best['episodes_per_min']} ep/min, {best['steps_per_second']} steps/s)"
    )
    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "split": args.split,
                    "episodes_per_level": len(tasks),
                    "slots": args.slots,
                    "health": health,
                    "peak_concurrency": best["concurrency"],
                    "levels": rows,
                },
                indent=2,
            )
        )
        print(f"wrote {path}")


if __name__ == "__main__":
    main()

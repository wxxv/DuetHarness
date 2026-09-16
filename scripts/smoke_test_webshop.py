"""End-to-end check of the WebShop runtime against the frozen task set.

Boots the text environment on the full product set, asserts that the goals and
prices it serves are byte-identical to ``data/webshop/processed/``, then plays a
scripted episode (search -> click item -> buy) and reports the verifier reward.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

GOAL_SEED = 233


def load_frozen(processed_dir: Path) -> tuple[list[dict], dict[str, float]]:
    goals = [json.loads(line) for line in (processed_dir / "goals.jsonl").open()]
    prices = json.loads((processed_dir / "product_prices.json").read_text())
    return goals, prices


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--webshop-dir", default="third_party/WebShop")
    parser.add_argument("--processed-dir", default="data/webshop/processed")
    parser.add_argument("--goal-index", type=int, default=500, help="first dev task")
    args = parser.parse_args()

    root = Path.cwd()
    sys.path.insert(0, str((root / args.webshop_dir).resolve()))

    frozen_goals, frozen_prices = load_frozen((root / args.processed_dir).resolve())

    from web_agent_site.envs import WebAgentTextEnv

    print("booting WebAgentTextEnv on the full product set ...", flush=True)
    start = time.time()
    random.seed(GOAL_SEED)
    env = WebAgentTextEnv(observation_mode="text", human_goals=True, num_products=None)
    server = env.server
    rss_gb = int(Path("/proc/self/statm").read_text().split()[1]) * 4096 / 1e9
    print(f"boot: {time.time() - start:.0f}s, resident memory: {rss_gb:.1f} GB")

    print(f"goals served: {len(server.goals)}")
    assert len(server.goals) == len(frozen_goals), "goal count differs from frozen set"

    mismatched = [
        i
        for i, (live, frozen) in enumerate(zip(server.goals, frozen_goals))
        if live["asin"] != frozen["asin"]
        or live["instruction_text"] != frozen["instruction_text"]
        or live["price_upper"] != frozen["price_upper"]
    ]
    print(f"goal mismatches vs frozen file: {len(mismatched)}")

    price_mismatches = sum(
        1 for asin, price in frozen_prices.items() if server.product_prices.get(asin) != price
    )
    print(f"product price mismatches: {price_mismatches}")

    idx = args.goal_index
    obs, _ = env.reset(session=idx)
    goal = frozen_goals[idx]
    print(f"\n--- goal {idx} ---\n{env.instruction_text}")
    print(f"target asin: {goal['asin']}  price_upper: {goal['price_upper']}")

    query = " ".join(goal["instruction_text"].split()[:8])
    obs, reward, done, info = env.step(f"search[{query}]")
    print(f"\nsearch returned {obs.count('[SEP]')} segments; first 400 chars:\n{obs[:400]}")

    clickables = [a for a in env.get_available_actions()["clickables"] if a.startswith("b0")]
    print(f"\nclickable asins on page 1: {clickables[:5]}")
    if clickables:
        env.step(f"click[{clickables[0]}]")
        obs, reward, done, info = env.step("click[buy now]")
        print(f"bought {clickables[0]} -> reward={reward} done={done}")

    # The scripted episode buys an arbitrary hit, so a zero reward is expected;
    # score the target product directly to confirm the verifier path works.
    from web_agent_site.engine.goal import get_reward

    target = server.product_item_dict[goal["asin"]]
    target_reward = get_reward(
        target,
        server.goals[idx],
        price=server.product_prices[goal["asin"]],
        options={k: v[0] for k, v in target.get("options", {}).items()},
    )
    print(f"reward for buying the target product: {target_reward}")

    env.close()

    ok = not mismatched and price_mismatches == 0 and target_reward > 0
    print("\nfrozen-task consistency:", "OK" if ok else "MISMATCH")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()

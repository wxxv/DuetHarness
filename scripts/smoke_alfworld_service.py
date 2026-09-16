"""End-to-end smoke check of the ALFWorld chain against a live service.

Three things have to hold before any ALFWorld number is worth reporting, and none
of them can be checked with a fake environment, because each is a claim about the
real game agreeing with what we froze:

* **Task identity.** The episode the service opens is the game the split names,
  and the instruction the policy reads is the `task_text` recorded in the split.
  If these drift, every result is scored against a task the policy never saw.
* **Action space.** The commands the adapter's language describes are the commands
  the game accepts, and the expert walkthrough is admissible at every step. A gap
  here shows up as a low score that looks like a policy failure.
* **Reward path.** The gold walkthrough reaches reward 1.0 through the whole
  chain -- service, client, `Episode`, trajectory -- and a wrong plan does not.
  Without both directions, a reward that is always 1 and a reward that is always
  0 are indistinguishable from a working one.

Also checked: the opening observation the policy reads is the room description,
with TextWorld's banner and its restatement of the task removed, since the episode
renders the task itself.

Run in the `duet` env, against a service started in the `alfworld` env:

    python -m duet.scripts.serve_alfworld --slots 8      # alfworld env
    python scripts/smoke_alfworld_service.py --episodes 24
"""

from __future__ import annotations

import argparse
import asyncio
import random
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from duet.envs.alfworld.client import ALFWorldClient
from duet.envs.alfworld.tasks import load_gold_records, load_split
from duet.harness.h0 import initial_harness
from duet.rollout.driver import run_episode
from duet.rollout.sampler import ScriptedSampler


async def check_task_identity_and_actions(
    client: ALFWorldClient, records: list[dict], failures: list[str]
) -> Counter:
    """Open each game and walk the expert plan by hand, checking as we go."""
    verbs: Counter = Counter()
    for record in records:
        session = await client.open_session(record["game_index"])
        label = record["game_id"]

        if session.instruction_text != record["task_text"]:
            failures.append(
                f"{label}: instruction differs from the split\n"
                f"    service: {session.instruction_text!r}\n"
                f"    split:   {record['task_text']!r}"
            )

        text = session.observation.text
        if text.strip().startswith("-="):
            failures.append(f"{label}: opening observation still carries TextWorld's banner")
        if record["task_text"].strip() in text:
            failures.append(f"{label}: opening observation restates the task, shown twice")
        if "you see" not in text.lower() and "you are in" not in text.lower():
            failures.append(
                f"{label}: opening observation lost the room description: {text[:120]!r}"
            )

        observation = session.observation
        for index, raw in enumerate(record["walkthrough"]):
            action = raw.strip().lower()
            verbs[action.split()[0] if action else "?"] += 1
            if action not in observation.admissible:
                failures.append(
                    f"{label}: expert step {index + 1} {action!r} is not admissible; "
                    f"the game offers {observation.admissible[:6]}"
                )
                break
            outcome = await client.step(session.session_id, action)
            if not outcome.action_recognised:
                failures.append(f"{label}: step {index + 1} {action!r} reported unrecognised")
            observation = outcome.observation
            if outcome.done:
                if outcome.reward != 1.0:
                    failures.append(f"{label}: expert plan finished with reward {outcome.reward}")
                break
        else:
            failures.append(f"{label}: expert plan ran out without the game ending")

        await client.close_session(session.session_id)
    return verbs


async def check_reward_path(
    client: ALFWorldClient, records: list[dict], failures: list[str]
) -> tuple[int, int]:
    """The gold plan wins and a wrong plan does not, both through `Episode`."""
    spec = initial_harness("alfworld")
    tasks = {}
    for split in ("train_rl", "train_sft", "valid"):
        tasks.update({task.goal_index: task for task in load_split(split)})

    won = 0
    for record in records:
        task = tasks[record["game_index"]]
        plan = [a.strip().lower() for a in record["walkthrough"]]
        trajectory = await run_episode(task, spec, client, ScriptedSampler(plan))
        if trajectory.reward == 1.0 and trajectory.end_reason == "completed":
            won += 1
        else:
            failures.append(
                f"{record['game_id']}: expert episode scored {trajectory.reward} "
                f"end_reason={trajectory.end_reason}"
            )

    # The other direction. A plausible-looking but wrong plan must score 0, or a
    # reward of 1 says nothing.
    lost = 0
    for record in records[:4]:
        task = tasks[record["game_index"]]
        trajectory = await run_episode(task, spec, client, ScriptedSampler(["look"]))
        if trajectory.reward == 0.0:
            lost += 1
        else:
            failures.append(
                f"{record['game_id']}: doing nothing but `look` scored "
                f"{trajectory.reward}, so the reward is not measuring the task"
            )
    return won, lost


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="train_rl")
    parser.add_argument("--episodes", type=int, default=24)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    gold = load_gold_records(args.split)
    # Spread over task types rather than taking a prefix: the splits are grouped
    # by task type, so the first N games would all be the same kind and the
    # appliance verbs (heat/cool/clean) would never be exercised.
    random.Random(args.seed).shuffle(gold)
    records = gold[: args.episodes]

    by_type = Counter(r["task_type"] for r in records)
    print(f"{len(records)} games from {args.split}")
    for name, count in sorted(by_type.items()):
        print(f"  {name:28s} {count}")
    print()

    failures: list[str] = []
    async with ALFWorldClient() as client:
        [health] = await client.health()
        if not health.get("ready"):
            print("no ALFWorld service is ready; start one with serve_alfworld", file=sys.stderr)
            return 2
        print(f"service: {health['num_games']} games, {health['num_slots']} slots\n")

        verbs = await check_task_identity_and_actions(client, records, failures)
        won, lost = await check_reward_path(client, records, failures)

    print(f"expert verbs exercised: {dict(sorted(verbs.items(), key=lambda kv: -kv[1]))}")
    print(f"expert episodes won:    {won}/{len(records)}")
    print(f"`look`-only episodes scoring 0: {lost}/4")
    print()

    if failures:
        print(f"FAIL: {len(failures)} problem(s)")
        for line in failures[:20]:
            print(f"  - {line}")
        return 1
    print("PASS: task identity, action space and reward path all agree")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))

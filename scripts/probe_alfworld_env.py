"""Does one frozen ALFWorld game load and step? Run in the `alfworld` conda env.

This is the reconnaissance behind duet/envs/alfworld/: it answers the questions
the env service design depends on, and nothing else.

    conda activate alfworld
    python scripts/probe_alfworld_env.py

Deliberately bypasses `AlfredTWEnv.collect_game_files`, which walks the whole
split directory (6,374 traj_data.json reads for train) to rediscover the game set
we already froze. `init_env` only ever hands `self.game_files` to
`textworld.gym.register_games`, so registering one game by path is the same code
path with the directory walk removed -- and it means a session is opened on the
`game_index` from our own splits rather than on whatever order os.walk returned.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import textworld
import textworld.gym
from alfworld.agents.environment.alfred_tw_env import AlfredDemangler, AlfredInfos

REPO_ROOT = Path(__file__).resolve().parent.parent
ALFWORLD_DATA_ROOT = REPO_ROOT / "data" / "alfworld"
ALFWORLD_SPLITS_DIR = ALFWORLD_DATA_ROOT / "splits"


def load_records(split: str) -> list[dict]:
    path = ALFWORLD_SPLITS_DIR / f"{split}.jsonl"
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def make_env(game_file: Path, *, max_steps: int):
    """One game, wrapped the way AlfredTWEnv wraps it.

    `expert_plan` is deliberately absent from `request_infos`: AlfredTWEnv adds
    it only under `training_method='dagger'`, and it is the expert's next action
    -- gold, and exactly what must not be reachable from a rollout.
    """
    request_infos = textworld.EnvInfos(won=True, admissible_commands=True, extras=["gamefile"])
    env_id = textworld.gym.register_games(
        [str(game_file)],
        request_infos,
        batch_size=1,
        asynchronous=True,
        max_episode_steps=max_steps,
        wrappers=[AlfredDemangler(shuffle=False), AlfredInfos],
    )
    return textworld.gym.make(env_id)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="train_rl")
    parser.add_argument("--index", type=int, default=0, help="position within the split")
    parser.add_argument("--max-steps", type=int, default=50)
    parser.add_argument("--walkthrough", action="store_true", help="replay the expert plan")
    args = parser.parse_args()

    records = load_records(args.split)
    record = records[args.index]
    game_file = ALFWORLD_DATA_ROOT / record["game_file"]

    print(f"split      {args.split}[{args.index}]  of {len(records)}")
    print(f"game_id    {record['game_id']}")
    print(f"game_index {record['game_index']}")
    print(f"task_type  {record['task_type']}   floor_plan {record['floor_plan']}")
    print(f"frozen goal: {record['task_text']!r}")
    print()

    started = time.perf_counter()
    env = make_env(game_file, max_steps=args.max_steps)
    registered = time.perf_counter() - started

    started = time.perf_counter()
    obs, infos = env.reset()
    reset_seconds = time.perf_counter() - started
    print(f"register {registered:.3f}s   reset {reset_seconds:.3f}s")
    print()
    print("--- initial observation ---")
    print(obs[0])
    print("--- end observation ---")
    print()
    print(f"info keys: {sorted(infos.keys())}")
    print(f"admissible commands: {len(infos['admissible_commands'][0])}")
    print(f"  first 12: {infos['admissible_commands'][0][:12]}")
    print(f"won: {infos['won'][0]}")
    print(f"gamefile: {infos.get('extra.gamefile', [None])[0]}")
    print()

    # Does the frozen goal text actually appear in what the policy is shown?
    goal = record["task_text"]
    print(f"frozen goal appears verbatim in observation: {goal in obs[0]}")
    print()

    if args.walkthrough:
        plan = record["walkthrough"]
        print(f"--- replaying the {len(plan)}-step expert plan ---")
        step_times = []
        for i, action in enumerate(plan):
            started = time.perf_counter()
            obs, scores, dones, infos = env.step([action])
            step_times.append(time.perf_counter() - started)
            print(
                f"  {i + 1:2d}. {action:<40s} score={scores[0]} done={dones[0]} "
                f"won={infos['won'][0]} ({step_times[-1] * 1000:.0f}ms)"
            )
        print()
        print(f"final: score={scores[0]} done={dones[0]} won={infos['won'][0]}")
        print(f"mean step {sum(step_times) / len(step_times) * 1000:.0f}ms")
        print(f"observation after last action:\n{obs[0]}")

    env.close()


if __name__ == "__main__":
    main()

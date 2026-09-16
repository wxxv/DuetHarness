"""Independently re-check the frozen ALFWorld game set and its partitions.

Run after ``prepare_alfworld_data.py`` (or after moving the data) to confirm the
splits still satisfy the pre-registered protocol.

This re-reads every ``game.tw-pddl`` rather than trusting the records: the goal
text a record carries is re-extracted from the game file and compared, and the
file's digest is re-hashed. That is the check with teeth here. A record whose
goal has drifted from its game file would show up as a task the reports describe
one way and the policy is shown another -- silently, and only in the numbers.

    python scripts/verify_alfworld_data.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

PARTITION_SEED = 20260603
TASK_PREFIX = "Your task is to:"
OFFICIAL_TASK_TYPES = {
    "pick_and_place_simple",
    "look_at_obj_in_light",
    "pick_clean_then_place_in_recep",
    "pick_heat_then_place_in_recep",
    "pick_cool_then_place_in_recep",
    "pick_two_obj_and_place",
}
EXPECTED = {
    "num_games": 4027,
    "train": 3553,
    "train_sft": 1776,
    "train_rl": 1777,
    "valid": 200,
    "test_unseen": 134,
    "test_seen": 140,
}
SPLITS = ("train", "train_sft", "train_rl", "valid", "test_unseen", "test_seen")


def sha256_of(path: Path, chunk: int = 1 << 22) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def task_text_of(grammar: str) -> str:
    start = grammar.index('"""') + 3
    obj, _ = json.JSONDecoder().raw_decode(grammar[start:].lstrip())
    entries = obj["task"]
    if len(entries) != 1:
        raise ValueError(f"expected 1 task entry, found {len(entries)}")
    return entries[0]["rhs"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data/alfworld")
    args = parser.parse_args()

    data_dir = Path(args.data_dir).resolve()
    splits_dir = data_dir / "splits"
    manifest = json.loads((data_dir / "manifest.json").read_text())

    checks: list[tuple[str, bool, str]] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        checks.append((name, bool(ok), detail))

    # -- the frozen game set -------------------------------------------------
    games_path = data_dir / manifest["games_file"]["path"]
    games = [json.loads(line) for line in games_path.open() if line.strip()]
    by_id = {g["game_id"]: g for g in games}

    check("games count", len(games) == EXPECTED["num_games"], f"{len(games)}")
    check("games file hash", sha256_of(games_path) == manifest["games_file"]["sha256"])
    check("game_index is frozen order", all(g["game_index"] == i for i, g in enumerate(games)))
    check("game_id unique", len(by_id) == len(games))
    check("partition seed recorded", manifest["partition_seed"] == PARTITION_SEED)
    check(
        "task types are the official six",
        {g["task_type"] for g in games} <= OFFICIAL_TASK_TYPES,
    )
    check(
        "every goal carries the templated prefix",
        all(g["task_text"].startswith(TASK_PREFIX) for g in games),
    )
    check(
        "goal is task_text minus the prefix",
        all(g["goal"] == g["task_text"][len(TASK_PREFIX) :].strip() for g in games),
    )

    # -- the game files themselves -------------------------------------------
    # `game_file` is recorded relative to the dataset root, i.e. data/alfworld.
    missing = 0
    bad_hash = 0
    goal_drift = 0
    unsolvable = 0
    multi_task = 0
    for game in games:
        path = data_dir / game["game_file"]
        if not path.exists():
            missing += 1
            continue
        if sha256_of(path) != game["game_sha256"]:
            bad_hash += 1
            continue
        payload = json.loads(path.read_text())
        if not payload.get("solvable"):
            unsolvable += 1
        try:
            if task_text_of(payload["grammar"]) != game["task_text"]:
                goal_drift += 1
        except ValueError:
            multi_task += 1
    check("every game file present", missing == 0, f"missing {missing}")
    check("every game file hash matches", bad_hash == 0, f"mismatched {bad_hash}")
    check("every game still solvable", unsolvable == 0, f"unsolvable {unsolvable}")
    check("exactly one task entry per grammar", multi_task == 0, f"multi {multi_task}")
    check("goal text matches its game file", goal_drift == 0, f"drifted {goal_drift}")

    # -- the splits ----------------------------------------------------------
    ids: dict[str, list[str]] = {}
    for name in SPLITS:
        payload = json.loads((splits_dir / f"{name}.json").read_text())
        ids[name] = payload["game_ids"]
        check(f"{name} count", len(ids[name]) == EXPECTED[name], f"{len(ids[name])}")
        check(f"{name} unique", len(set(ids[name])) == len(ids[name]))
        check(
            f"{name} hash",
            sha256_of(splits_dir / f"{name}.json") == manifest["splits"][name]["index_sha256"],
        )
        records = [json.loads(line) for line in (splits_dir / f"{name}.jsonl").open() if line.strip()]
        check(
            f"{name} records match games",
            [r["game_id"] for r in records] == ids[name]
            and all(r["task_text"] == by_id[r["game_id"]]["task_text"] for r in records)
            and all(r["game_sha256"] == by_id[r["game_id"]]["game_sha256"] for r in records),
        )
        check(
            f"{name} drawn from {payload['official_split']}",
            all(by_id[g]["official_split"] == payload["official_split"] for g in ids[name]),
        )

    train, sft, rl = (set(ids[k]) for k in ("train", "train_sft", "train_rl"))
    valid, unseen, seen = (set(ids[k]) for k in ("valid", "test_unseen", "test_seen"))

    check("sft/rl disjoint", not sft & rl)
    check("sft+rl == official train", sft | rl == train)
    check(
        "train/valid/test pairwise disjoint",
        not (
            train & valid
            or train & unseen
            or train & seen
            or valid & unseen
            or valid & seen
            or unseen & seen
        ),
    )
    check(
        "splits cover the frozen game set",
        train | valid | unseen | seen == set(by_id),
    )

    def dirs_of(group: set[str]) -> set[str]:
        return {by_id[g]["task_dir"] for g in group}

    def plans_of(group: set[str]) -> set[str]:
        return {by_id[g]["floor_plan"] for g in group}

    # No task directory may straddle the SFT/RL boundary: Phase-E's transfer
    # batch is task-disjoint from its evidence batch only if sibling games --
    # same task spec, same scene, different object placement -- cannot be split.
    check("no task dir straddles sft/rl", not dirs_of(sft) & dirs_of(rl))

    # 'unseen' is a claim about scenes, and it is the one the primary test rests
    # on. 'seen' sets legitimately share scenes with train, so they are reported
    # rather than asserted.
    check("test_unseen shares no task dir with train", not dirs_of(unseen) & dirs_of(train))
    check("test_unseen shares no floor plan with train", not plans_of(unseen) & plans_of(train))

    # -- reproducibility of the partition ------------------------------------
    by_dir: dict[str, list[str]] = defaultdict(list)
    for game_id in sorted(train):
        by_dir[by_id[game_id]["task_dir"]].append(game_id)
    shuffled = sorted(by_dir)
    random.Random(PARTITION_SEED).shuffle(shuffled)
    target = len(train) // 2
    replay: list[str] = []
    for task_dir in shuffled:
        if len(replay) >= target:
            break
        replay.extend(by_dir[task_dir])
    check("sft partition reproducible", sorted(set(replay)) == ids["train_sft"])
    check("rl partition reproducible", sorted(train - set(replay)) == ids["train_rl"])

    # -- recorded overlap audit still true -----------------------------------
    audit = manifest.get("eval_overlap_with_train") or {}
    role_to_split = {"valid_train": "valid", "valid_unseen": "test_unseen", "valid_seen": "test_seen"}
    for official, split_name in role_to_split.items():
        recorded = audit.get(official) or {}
        group = set(ids[split_name])
        check(
            f"{official} overlap audit accurate",
            recorded.get("games") == len(group)
            and recorded.get("games_shared_with_train") == len(group & train)
            and recorded.get("task_dirs_shared_with_train") == len(dirs_of(group) & dirs_of(train))
            and recorded.get("floor_plans_shared_with_train") == len(plans_of(group) & plans_of(train)),
        )

    width = max(len(name) for name, _, _ in checks)
    failed = 0
    for name, ok, detail in checks:
        failed += not ok
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:<{width}}  {detail}")
    print(f"\n{len(checks) - failed}/{len(checks)} checks passed")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()

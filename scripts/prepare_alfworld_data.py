"""Freeze the ALFWorld game set and build the DuetHarness data partitions.

The game list reproduces ``AlfredTWEnv.collect_game_files`` filter for filter, so
a game that appears here is a game the official TextWorld environment would
serve, and one it skips is skipped here for the same reason:

    drop trial dirs whose path contains 'movable' or 'Sliced'  (unsupported)
    drop task types outside the official six
    drop trials with no game.tw-pddl                           (no TextWorld game)
    drop games with no 'solvable' key, or solvable == false

Two things differ from ``prepare_webshop_data.py``, both in ALFWorld's favour.

**There is no RNG to pin.** WebShop had to seed ``generate_product_prices``
because the price ceiling entered both the instruction and the reward, and an
unseeded rollout would pair a frozen goal with a different price. Here the goal
text is compiled into ``game.tw-pddl`` under ``grammar``, exactly one ``task``
entry per game; ``goal_desc_human_anns_prob`` defaults to 0 and ``AlfredTWEnv``
ignores it outright ("loading games as they are"). The three human annotations in
``traj_data.json`` reach only the THOR path and ``alfworld-generate``. So the
task set is frozen upstream, and this script records it rather than deriving it.

**There is no official index to inherit.** WebShop's goal order came from
``random.seed(233); shuffle(goals)``, so index *i* named the same task the
official env serves at *i*. ALFWorld collects games with ``os.walk``, whose order
is filesystem-dependent and therefore not an identity anyone can reproduce. The
identity here is the game path; ``game_index`` is this script's own frozen
ordering (sorted by split, then by relative path) and is a convenience, not an
official coordinate.

Split roles, and why:

    official train       -> train, partitioned into train_sft / train_rl
    official valid_train -> valid        (checkpoint selection, early stopping)
    official valid_unseen-> test_unseen  (primary closed test, novel scenes)
    official valid_seen  -> test_seen    (secondary closed test, seen scenes)

``valid_seen`` and ``valid_unseen`` are the two sets the ALFWorld literature
reports, so neither is spent on selection; ``valid_train`` is shipped by upstream
for exactly this train-distribution role, and its 200 games match WebShop's
``dev[0:200]`` so §4.1's selection-precision arithmetic carries over unchanged.

The SFT/RL partition is drawn over **task directories**, not games. A task
directory is one task specification in one scene, and its 1-3 sibling games
differ only in initial object placement -- every sibling pair in official train
has a distinct ``pddl_problem``, but they are far closer than two random games.
Phase-E's reward is the gain on an evidence batch against a task-disjoint
transfer batch, so a sibling straddling that boundary would let same-task fixing
be scored as transfer. Assigning whole task directories makes the disjointness
structural.

    python scripts/prepare_alfworld_data.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

PARTITION_SEED = 20260603

#: ``TASK_TYPES`` in alfworld/agents/environment/alfred_tw_env.py, ids 1-6, which
#: is also the default ``env.task_types`` in configs/base_config.yaml.
OFFICIAL_TASK_TYPES = (
    "pick_and_place_simple",
    "look_at_obj_in_light",
    "pick_clean_then_place_in_recep",
    "pick_heat_then_place_in_recep",
    "pick_cool_then_place_in_recep",
    "pick_two_obj_and_place",
)

#: Every templated goal opens with this. WebShop had the same shape of problem
#: with ``Instruction: `` scraped back out of the rendered page, and the lesson
#: there was that the prefix has to be handled in one place or the task text a
#: record carries drifts from the one the policy reads. Both forms are stored.
TASK_PREFIX = "Your task is to:"

#: official split -> our split name
ROLES = {
    "train": "train",
    "valid_train": "valid",
    "valid_unseen": "test_unseen",
    "valid_seen": "test_seen",
}

DESCRIPTIONS = {
    "train": "official ALFWorld train pool",
    "train_sft": "cold-start SFT partition (editor demonstrations)",
    "train_rl": "online RL partition, Phase-E and Phase-P",
    "valid": "official valid_train; checkpoint selection and early stopping",
    "test_unseen": "official valid_unseen; primary closed test, novel scenes",
    "test_seen": "official valid_seen; secondary closed test, seen scenes",
}


def sha256_of(path: Path, chunk: int = 1 << 22) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def task_text_of(grammar: str) -> str:
    """The single templated goal compiled into a game's grammar.

    ``grammar`` is a TextWorld ``.twl2`` source, not JSON: a ``grammar :: \"\"\"
    {...} \"\"\";`` block followed by further declarations. Decoding just the
    first object is what makes this robust; a regex over the whole file would
    also match ``task`` keys in the trailing sections.
    """
    start = grammar.index('"""') + 3
    obj, _ = json.JSONDecoder().raw_decode(grammar[start:].lstrip())
    entries = obj["task"]
    if len(entries) != 1:
        raise ValueError(f"expected 1 task entry, found {len(entries)}")
    return entries[0]["rhs"]


def collect_games(raw_root: Path, official_split: str) -> list[dict]:
    """Official games of one split, in frozen sorted-path order."""
    root = raw_root / "json_2.1.1" / official_split
    if not root.is_dir():
        raise SystemExit(f"missing {root}; run scripts/download_alfworld_raw.py first")

    games: list[dict] = []
    skipped: Counter[str] = Counter()
    for traj_path in sorted(root.rglob("traj_data.json")):
        game_dir = traj_path.parent
        rel = game_dir.relative_to(root).as_posix()

        if "movable" in rel or "Sliced" in rel:
            skipped["movable_or_sliced"] += 1
            continue
        traj = json.loads(traj_path.read_text())
        if traj.get("task_type") not in OFFICIAL_TASK_TYPES:
            skipped["task_type"] += 1
            continue
        game_path = game_dir / "game.tw-pddl"
        if not game_path.exists():
            skipped["no_game_file"] += 1
            continue
        game = json.loads(game_path.read_text())
        if "solvable" not in game:
            skipped["no_solvable_key"] += 1
            continue
        if not game["solvable"]:
            skipped["unsolvable"] += 1
            continue

        task_dir, trial_id = rel.split("/")
        task_text = task_text_of(game["grammar"])
        goal = task_text[len(TASK_PREFIX) :].strip() if task_text.startswith(TASK_PREFIX) else task_text
        walkthrough = game.get("walkthrough") or []

        games.append(
            {
                "game_id": f"{official_split}/{rel}",
                "official_split": official_split,
                "task_dir": task_dir,
                "trial_id": trial_id,
                "task_type": traj["task_type"],
                "floor_plan": traj["scene"]["floor_plan"],
                "task_text": task_text,
                "goal": goal,
                "game_file": str(game_path.relative_to(raw_root.parent)),
                "game_sha256": sha256_of(game_path),
                # Gold. A policy-visible loader must strip these; they are kept
                # because expert plan length is the difficulty proxy for failure
                # analysis and the params are what the verifier checks.
                "expert_steps": len(walkthrough),
                "walkthrough": walkthrough,
                "pddl_params": traj.get("pddl_params"),
            }
        )

    print(f"  {official_split:12s} {len(games):5d} games   skipped {dict(skipped) or '{}'}")
    return games


def partition_by_task_dir(games: list[dict], seed: int) -> tuple[list[str], list[str]]:
    """Split game ids into (sft, rl) by assigning whole task directories.

    Task directories are shuffled once, then filled into the SFT side until it
    holds half the games. The boundary therefore lands on a directory edge and
    the two halves are near-equal rather than exactly equal -- which is the price
    of never splitting a sibling group, and it is the cheaper side of that trade.
    """
    by_dir: dict[str, list[str]] = defaultdict(list)
    for game in games:
        by_dir[game["task_dir"]].append(game["game_id"])

    dirs = sorted(by_dir)
    random.Random(seed).shuffle(dirs)

    target = len(games) // 2
    sft: list[str] = []
    for task_dir in dirs:
        if len(sft) >= target:
            break
        sft.extend(by_dir[task_dir])
    sft_set = set(sft)
    rl = [g["game_id"] for g in games if g["game_id"] not in sft_set]
    return sorted(sft_set), sorted(rl)


def write_split(
    out_dir: Path,
    name: str,
    game_ids: list[str],
    by_id: dict[str, dict],
    official_split: str | list[str],
) -> dict:
    index_path = out_dir / f"{name}.json"
    record_path = out_dir / f"{name}.jsonl"

    index_path.write_text(
        json.dumps(
            {
                "split": name,
                "official_split": official_split,
                "description": DESCRIPTIONS[name],
                "partition_seed": PARTITION_SEED,
                "count": len(game_ids),
                "game_ids": game_ids,
            },
            indent=2,
        )
    )
    with record_path.open("w") as handle:
        for game_id in game_ids:
            record = dict(by_id[game_id])
            record["split"] = name
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    return {
        "count": len(game_ids),
        "index_file": index_path.name,
        "record_file": record_path.name,
        "index_sha256": sha256_of(index_path),
        "records_sha256": sha256_of(record_path),
        "task_dirs": len({by_id[g]["task_dir"] for g in game_ids}),
        "floor_plans": len({by_id[g]["floor_plan"] for g in game_ids}),
        "task_types": dict(sorted(Counter(by_id[g]["task_type"] for g in game_ids).items())),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", default="data/alfworld/raw")
    parser.add_argument("--out-dir", default="data/alfworld")
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    processed_dir = out_dir / "processed"
    splits_dir = out_dir / "splits"
    processed_dir.mkdir(parents=True, exist_ok=True)
    splits_dir.mkdir(parents=True, exist_ok=True)

    print("[1/3] collecting official games ...", flush=True)
    per_split = {name: collect_games(raw_dir, name) for name in ROLES}

    all_games: list[dict] = []
    for name in ROLES:
        all_games.extend(per_split[name])
    for index, game in enumerate(all_games):
        game["game_index"] = index

    games_path = processed_dir / "games.jsonl"
    with games_path.open("w") as handle:
        for game in all_games:
            handle.write(json.dumps(game, ensure_ascii=False) + "\n")
    by_id = {game["game_id"]: game for game in all_games}

    print("[2/3] partitioning official train by task directory ...", flush=True)
    train = per_split["train"]
    sft_ids, rl_ids = partition_by_task_dir(train, PARTITION_SEED)
    train_ids = [g["game_id"] for g in train]

    assert set(sft_ids) | set(rl_ids) == set(train_ids)
    assert not set(sft_ids) & set(rl_ids)
    sft_dirs = {by_id[g]["task_dir"] for g in sft_ids}
    rl_dirs = {by_id[g]["task_dir"] for g in rl_ids}
    assert not sft_dirs & rl_dirs, "a task directory straddles the SFT/RL boundary"

    print("[3/3] writing splits ...", flush=True)
    specs = [
        ("train", train_ids, "train"),
        ("train_sft", sft_ids, "train"),
        ("train_rl", rl_ids, "train"),
        ("valid", [g["game_id"] for g in per_split["valid_train"]], "valid_train"),
        ("test_unseen", [g["game_id"] for g in per_split["valid_unseen"]], "valid_unseen"),
        ("test_seen", [g["game_id"] for g in per_split["valid_seen"]], "valid_seen"),
    ]

    # Protocol-relevant and easy to forget: 'seen' means seen *scenes*, so the
    # validation and seen-test sets share task directories with train even though
    # no game is shared. Recorded so the overlap is audited rather than assumed.
    train_dirs = {g["task_dir"] for g in train}
    train_plans = {g["floor_plan"] for g in train}
    overlap = {}
    for official in ("valid_train", "valid_unseen", "valid_seen"):
        games = per_split[official]
        dirs = {g["task_dir"] for g in games}
        plans = {g["floor_plan"] for g in games}
        overlap[official] = {
            "games": len(games),
            "games_shared_with_train": len({g["game_id"] for g in games} & set(train_ids)),
            "task_dirs": len(dirs),
            "task_dirs_shared_with_train": len(dirs & train_dirs),
            "floor_plans": len(plans),
            "floor_plans_shared_with_train": len(plans & train_plans),
        }

    download_path = raw_dir / "download.json"
    manifest = {
        "dataset": "ALFWorld (TextWorld games, json_2.1.1 + json_2.1.3 tw-pddl)",
        "raw_archives": json.loads(download_path.read_text()) if download_path.exists() else {},
        "partition_seed": PARTITION_SEED,
        "num_games": len(all_games),
        "official_task_types": list(OFFICIAL_TASK_TYPES),
        "game_order": "sorted by official split in ROLES order, then by relative path",
        "goal_source": (
            "grammar 'task' entry inside game.tw-pddl; one entry per game, "
            "goal_desc_human_anns_prob=0 and AlfredTWEnv ignores it"
        ),
        "split_roles": ROLES,
        "games_file": {
            "path": str(games_path.relative_to(out_dir)),
            "sha256": sha256_of(games_path),
        },
        "gold_fields": ["walkthrough", "pddl_params", "expert_steps"],
        "eval_overlap_with_train": overlap,
        "splits": {},
    }
    for name, game_ids, official in specs:
        manifest["splits"][name] = write_split(splits_dir, name, game_ids, by_id, official)

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    print()
    for name, game_ids, official in specs:
        info = manifest["splits"][name]
        print(
            f"  {name:12s} {len(game_ids):5d} games  "
            f"{info['task_dirs']:4d} task-dirs  {info['floor_plans']:3d} plans  "
            f"<- {official}"
        )
    print(f"\nmanifest -> {out_dir / 'manifest.json'}")


if __name__ == "__main__":
    main()

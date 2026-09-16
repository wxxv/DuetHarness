"""Export DuetHarness ALFWorld partitions as AgentBench split JSON.

Harness-R1's ALFWorld worker reads ``data/alfworld/{split}.json`` and treats
the concatenated file lists as a positional index. We keep one bucket so that
index ``i`` is exactly the ``i``-th line of our ``{split}.jsonl``, not a
task-type regrouping like AgentBench's ``new_std.json``.

Game paths are rewritten from our ``raw/json_2.1.1/...`` records to the
``json_2.1.1/...`` layout AgentBench expects under ``ALFWORLD_DATA``.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from duet.config import ALFWORLD_DATA_ROOT, ALFWORLD_RAW_DIR, ALFWORLD_SPLITS_DIR, REPO_ROOT


def default_alfworld_logic_src() -> Path:
    """Locate alfred.pddl / alfred.twl2 without a machine-specific conda path."""
    prefixes = []
    if os.environ.get("CONDA_PREFIX"):
        prefixes.append(Path(os.environ["CONDA_PREFIX"]))
    prefixes.append(Path.home() / "anaconda3" / "envs" / "alfworld")
    for prefix in prefixes:
        matches = sorted(prefix.glob("lib/python*/site-packages/alfworld/data"))
        for candidate in matches:
            if (candidate / "alfred.pddl").is_file():
                return candidate
    return Path.home() / "anaconda3/envs/alfworld/lib/python3.12/site-packages/alfworld/data"

DEFAULT_AGENTBENCH_DATA = (
    REPO_ROOT / "Harness-R1" / "code" / "life-harness" / "AgentBench" / "data" / "alfworld"
)
DEFAULT_SPLITS = ("test_unseen", "test_seen")
RAW_PREFIX = "raw/"


def _agentbench_game_path(game_file: str) -> str:
    if game_file.startswith(RAW_PREFIX):
        return game_file[len(RAW_PREFIX) :]
    if game_file.startswith("json_2.1.1/"):
        return game_file
    raise ValueError(f"unexpected game_file {game_file!r}")


def export_split(split: str, dest_root: Path) -> dict:
    records_path = ALFWORLD_SPLITS_DIR / f"{split}.jsonl"
    if not records_path.exists():
        raise FileNotFoundError(f"missing {records_path}; run scripts/prepare_alfworld_data.py first")

    records = [json.loads(line) for line in records_path.read_text().splitlines() if line.strip()]
    files: list[str] = []
    mapping: list[dict] = []
    missing: list[str] = []
    for index, record in enumerate(records):
        relative = _agentbench_game_path(record["game_file"])
        resolved = dest_root / relative
        if not resolved.is_file():
            # Also accept the DuetHarness raw tree before the symlink exists.
            fallback = ALFWORLD_RAW_DIR / relative
            if not fallback.is_file():
                missing.append(relative)
        files.append(relative)
        mapping.append(
            {
                "index": index,
                "game_id": record["game_id"],
                "game_index": int(record["game_index"]),
                "task_type": record["task_type"],
                "game_file": relative,
            }
        )

    if missing:
        preview = "\n".join(missing[:8])
        raise FileNotFoundError(
            f"{len(missing)} game files missing under {dest_root} or {ALFWORLD_RAW_DIR}:\n{preview}"
        )

    dest_root.mkdir(parents=True, exist_ok=True)
    split_name = f"duet_{split}"
    payload = {split_name: files}
    (dest_root / f"{split_name}.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    )
    (dest_root / f"{split_name}.mapping.json").write_text(
        json.dumps(
            {
                "source_split": split,
                "agentbench_split": split_name,
                "count": len(files),
                "order": "DuetHarness jsonl file order",
                "items": mapping,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n"
    )
    return {"split": split_name, "count": len(files), "path": str(dest_root / f"{split_name}.json")}


def link_assets(dest_root: Path, logic_src: Path) -> None:
    dest_root.mkdir(parents=True, exist_ok=True)
    games = dest_root / "json_2.1.1"
    if games.exists() or games.is_symlink():
        if games.resolve() != (ALFWORLD_RAW_DIR / "json_2.1.1").resolve():
            raise FileExistsError(f"{games} already exists and does not point at our raw games")
    else:
        games.symlink_to(ALFWORLD_RAW_DIR / "json_2.1.1")

    logic_dir = dest_root / "logic"
    logic_dir.mkdir(exist_ok=True)
    for name in ("alfred.pddl", "alfred.twl2"):
        src = logic_src / name
        if not src.is_file():
            raise FileNotFoundError(f"missing ALFWorld logic file {src}")
        target = logic_dir / name
        if target.exists() or target.is_symlink():
            continue
        target.symlink_to(src)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dest",
        type=Path,
        default=DEFAULT_AGENTBENCH_DATA,
        help="AgentBench ALFWORLD_DATA directory",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=list(DEFAULT_SPLITS),
        help="DuetHarness partition names to export",
    )
    parser.add_argument(
        "--logic-src",
        type=Path,
        default=default_alfworld_logic_src(),
    )
    args = parser.parse_args()
    dest = args.dest.expanduser().resolve()
    link_assets(dest, args.logic_src.expanduser().resolve())
    for split in args.splits:
        info = export_split(split, dest)
        print(f"{info['split']}: {info['count']} games -> {info['path']}")
    print(f"ALFWORLD_DATA={dest}")
    print(f"source games={ALFWORLD_DATA_ROOT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

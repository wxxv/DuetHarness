"""Export DuetHarness DBBench partitions as AgentBench JSONL.

Harness-R1's DBBench worker reads a positional JSONL (``data_file``) and
treats line ``i`` as task index ``i``. Duet ``test`` is official
``standard.jsonl`` in the same order, so we write a gold-only copy under
AgentBench and a mapping back to Duet identities.

    python scripts/export_dbbench_split_for_harness_r1.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from duet.config import DBBENCH_RAW_DIR, DBBENCH_SPLITS_DIR, REPO_ROOT

DEFAULT_AGENTBENCH_DATA = (
    REPO_ROOT / "Harness-R1" / "code" / "life-harness" / "AgentBench" / "data" / "dbbench"
)
DEFAULT_SPLITS = ("test",)
DUET_ONLY_KEYS = (
    "origin",
    "origin_index",
    "task_id",
    "operation_family",
    "instruction_text",
    "goal_index",
    "split",
)
OFFICIAL_FILE = {
    "test": "standard.jsonl",
    "valid": "dev.jsonl",
}


def _official_payload(record: dict) -> dict:
    return {key: value for key, value in record.items() if key not in DUET_ONLY_KEYS}


def export_split(split: str, dest_root: Path) -> dict:
    records_path = DBBENCH_SPLITS_DIR / f"{split}.jsonl"
    if not records_path.exists():
        raise FileNotFoundError(f"missing {records_path}; run scripts/prepare_dbbench_data.py first")

    records = [json.loads(line) for line in records_path.read_text().splitlines() if line.strip()]
    official_name = OFFICIAL_FILE.get(split)
    if official_name is not None:
        official_path = DBBENCH_RAW_DIR / official_name
        official = [json.loads(line) for line in official_path.read_text().splitlines() if line.strip()]
        if split == "test" and official != [_official_payload(row) for row in records]:
            raise ValueError(
                f"{records_path} is not official {official_name} in file order; "
                "refusing to export a shifted AgentBench index"
            )
        payload_rows = official if split == "test" else [_official_payload(row) for row in records]
    else:
        payload_rows = [_official_payload(row) for row in records]

    mapping = []
    for index, record in enumerate(records):
        mapping.append(
            {
                "index": index,
                "task_id": record.get("task_id"),
                "goal_index": record.get("goal_index", index),
                "origin": record.get("origin"),
                "origin_index": record.get("origin_index"),
                "operation_family": record.get("operation_family"),
                "source": record.get("source"),
                "description": record.get("description") or record.get("instruction_text") or "",
            }
        )

    dest_root.mkdir(parents=True, exist_ok=True)
    split_name = f"duet_{split}"
    jsonl_path = dest_root / f"{split_name}.jsonl"
    with jsonl_path.open("w") as handle:
        for row in payload_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    (dest_root / f"{split_name}.mapping.json").write_text(
        json.dumps(
            {
                "source_split": split,
                "agentbench_split": split_name,
                "count": len(payload_rows),
                "order": "DuetHarness jsonl file order",
                "items": mapping,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n"
    )
    return {"split": split_name, "count": len(payload_rows), "path": str(jsonl_path)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=DEFAULT_AGENTBENCH_DATA)
    parser.add_argument("--splits", nargs="+", default=list(DEFAULT_SPLITS))
    args = parser.parse_args()
    dest = args.dest.expanduser().resolve()
    for split in args.splits:
        info = export_split(split, dest)
        print(f"{info['split']}: {info['count']} tasks -> {info['path']}")
    print(f"DBBENCH_DATA={dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

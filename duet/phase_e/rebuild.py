"""Rebuild cold-start demonstrations from the teacher's saved replies.

    python -m duet.phase_e.rebuild runs/archive/coldstart --out runs/archive/coldstart2

The demonstrations collected before `normalise_prefilled` recognised an
unmarked thinking block carry `<think></think>`: the reasoning was in the reply
all along, but the record was assembled from what the parser had found. Since
`proposals.jsonl` keeps every raw reply, the corpus can be repaired for nothing
rather than recollected for the price of the rollouts.

Only the assistant turn is rebuilt. The prompt is copied across verbatim,
because it was rendered by the prompt module as it stood at collection time and
re-rendering it now would mix two versions of the prompt in one corpus.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from duet.phase_e.editor import demonstration_response, parse_response

Reply = Mapping[str, Any]


def reply_index(proposals: Iterable[Reply]) -> dict[tuple[int, str], str]:
    """Map (batch index, patch id) to the raw reply that proposed it.

    The patch id is a content hash of the actions, so it identifies the reply
    across the round trip through the demonstration file. Batch index alone
    would not: every leg numbers its packets from zero.
    """
    index: dict[tuple[int, str], str] = {}
    for proposal in proposals:
        patch_id = str(proposal.get("patch_id") or "")
        raw = str(proposal.get("raw") or "")
        if not patch_id or not raw.strip():
            continue
        index[(int(proposal.get("batch_index") or 0), patch_id)] = raw
    return index


def rebuilt_demonstration(
    candidate: Mapping[str, Any], replies: Mapping[tuple[int, str], str]
) -> dict[str, Any] | None:
    """One demonstration with its reasoning restored, or None if it cannot be.

    None rather than the original record: a demonstration that keeps its empty
    thinking block is the defect this pass exists to remove, so passing one
    through would defeat the rebuild while looking like a success.
    """
    patch = parse_response(str(candidate.get("response") or "")).patch
    if patch is None:
        return None
    raw = replies.get((int(candidate.get("batch_index") or 0), patch.patch_id))
    if raw is None:
        return None
    response = demonstration_response(parse_response(raw))
    if response is None:
        return None
    return {**candidate, "response": response}


def rebuild_report(
    per_leg: Mapping[str, int], *, dropped: int, records: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """What the rebuild recovered, in the shape the run directory keeps.

    `without_reasoning` should always be zero -- `rebuilt_demonstration` drops
    those rather than writing them. It is reported anyway because that is the
    invariant the corpus was previously violating in silence.
    """
    words = sorted(len(parse_response(str(r.get("response") or "")).think.split()) for r in records)
    return {
        "total": len(records),
        "dropped": dropped,
        "per_leg": dict(per_leg),
        "without_reasoning": sum(1 for count in words if count == 0),
        "reasoning_words": {
            "median": words[len(words) // 2] if words else 0,
            "min": words[0] if words else 0,
            "max": words[-1] if words else 0,
        },
    }


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def rebuild_leg(leg: Path) -> tuple[list[dict[str, Any]], int]:
    """Rebuild one probe output directory, returning (records, dropped)."""
    replies = reply_index(_read_jsonl(leg / "proposals.jsonl"))
    records: list[dict[str, Any]] = []
    dropped = 0
    for candidate in _read_jsonl(leg / "sft_candidates.jsonl"):
        rebuilt = rebuilt_demonstration(candidate, replies)
        if rebuilt is None:
            dropped += 1
            continue
        records.append(rebuilt)
    return records, dropped


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="directory holding one probe output per leg")
    parser.add_argument("--out", type=Path, required=True, help="where to write the rebuilt corpus")
    args = parser.parse_args()

    legs = sorted(p for p in args.root.iterdir() if (p / "sft_candidates.jsonl").exists())
    if not legs:
        raise SystemExit(f"no leg under {args.root} has a sft_candidates.jsonl")

    args.out.mkdir(parents=True, exist_ok=True)
    total: list[dict[str, Any]] = []
    per_leg: dict[str, int] = {}
    total_dropped = 0
    for leg in legs:
        records, dropped = rebuild_leg(leg)
        total.extend(records)
        per_leg[leg.name] = len(records)
        total_dropped += dropped
        print(f"  {leg.name:<16} {len(records):>4} rebuilt, {dropped} dropped")

    path = args.out / "sft_candidates.jsonl"
    with path.open("w") as handle:
        for record in total:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    report = rebuild_report(per_leg, dropped=total_dropped, records=total)
    report["path"] = str(path.resolve())
    report["source"] = str(args.root.resolve())
    (args.out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))

    words = report["reasoning_words"]
    print(f"\n{report['total']} demonstrations rebuilt, {report['dropped']} dropped")
    print(f"  reasoning words  median {words['median']}  min {words['min']}  max {words['max']}")
    print(f"  without reasoning {report['without_reasoning']}")
    print(f"wrote {path}")
    return 0 if total else 1


if __name__ == "__main__":
    raise SystemExit(main())

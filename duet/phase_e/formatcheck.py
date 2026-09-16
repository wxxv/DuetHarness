"""Can the editor write a patch the validator accepts? Sampling only.

    python -m duet.phase_e.formatcheck --packets runs/archive/coldstart/h0_a/packets.jsonl \
        --editor-model-path tinker://... --k 8

No rollouts, so this costs sampling and a few seconds rather than an hour of
environment time, and can be run after every checkpoint. It answers the
narrower of the two questions Phase-E asks -- whether a patch comes out legal,
not whether it helps -- which is the one that has been the bottleneck.

It reports an interval, not a rate. Format validity at these sample counts is
noisy enough to have been misread repeatedly: two runs of the same untrained
model over the same packets scored 22/32 and 11/32, a 35-point spread from
nothing but sampling. A bare percentage invites a conclusion that the next run
overturns, so the interval is printed alongside and the comparison against a
second checkpoint is done as a difference with its own interval.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

from duet.config import EDITOR_MODEL
from duet.envs.registry import add_benchmark_argument
from duet.harness.patch import validate_patch
from duet.phase_e.editor import Proposal, TinkerEditor, TinkerEditorConfig
from duet.phase_e.prompt import CLOSING_INSTRUCTION, _current_harness, system_prompt
from duet.phase_e.score import load_harness


def wilson(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """A binomial interval that stays inside [0, 1] at small n.

    The normal approximation does not: at 2/32 it reaches below zero, and the
    counts here are small and often near an end of the range.
    """
    if total == 0:
        return (0.0, 0.0)
    phat = successes / total
    denominator = 1 + z**2 / total
    centre = (phat + z**2 / (2 * total)) / denominator
    margin = z * math.sqrt(phat * (1 - phat) / total + z**2 / (4 * total**2)) / denominator
    return (max(0.0, centre - margin), min(1.0, centre + margin))


def messages_for(markdown: str, spec: Any) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": system_prompt(benchmark=spec.benchmark)},
        {
            "role": "user",
            "content": "\n".join(
                [
                    "## The harness as it stands",
                    "",
                    _current_harness(spec),
                    "",
                    markdown,
                    "",
                    "---",
                    "",
                    CLOSING_INSTRUCTION,
                ]
            ),
        },
    ]


def assess(proposals: Sequence[Proposal], spec: Any) -> dict[str, Any]:
    total = len(proposals)
    parsed = [p for p in proposals if p.patch is not None]
    legal = 0
    illegal: Counter[str] = Counter()
    actions: Counter[str] = Counter()
    code_chars: list[int] = []
    for proposal in parsed:
        report = validate_patch(proposal.patch, spec)
        if report.ok:
            legal += 1
            for action in proposal.patch.actions:
                actions[str(action.get("type"))] += 1
        else:
            illegal[str(report.reason)[:70]] += 1
        code_chars.append(sum(len(a.get("code") or "") for a in proposal.patch.actions))
    parse_errors = Counter(p.parse_error[:70] for p in proposals if p.patch is None)
    closed = sum(1 for p in proposals if "</think>" in (p.raw or "").lower())
    thought = sum(1 for p in proposals if p.think.strip())
    return {
        "samples": total,
        "parsed": len(parsed),
        "legal": legal,
        "parse_rate": round(len(parsed) / total, 4) if total else 0.0,
        "legal_rate": round(legal / total, 4) if total else 0.0,
        "legal_interval": [round(x, 4) for x in wilson(legal, total)],
        "parse_interval": [round(x, 4) for x in wilson(len(parsed), total)],
        "closed_think": closed,
        "with_think": thought,
        "actions": dict(actions),
        "median_code_chars": sorted(code_chars)[len(code_chars) // 2] if code_chars else 0,
        "parse_errors": dict(parse_errors.most_common(6)),
        "illegal_reasons": dict(illegal.most_common(6)),
    }


def format_assessment(name: str, result: dict[str, Any]) -> str:
    low, high = result["legal_interval"]
    plow, phigh = result["parse_interval"]
    lines = [
        f"{name}",
        f"  legal   {result['legal']:3d}/{result['samples']:<3d} = {result['legal_rate']:.1%}"
        f"   95% CI [{low:.1%}, {high:.1%}]",
        f"  parsed  {result['parsed']:3d}/{result['samples']:<3d} = {result['parse_rate']:.1%}"
        f"   95% CI [{plow:.1%}, {phigh:.1%}]",
        f"  closed </think> {result['closed_think']}/{result['samples']}"
        f"   reasoning present {result['with_think']}/{result['samples']}",
        f"  actions {result['actions'] or '-'}   median code {result['median_code_chars']} chars",
    ]
    for reason, count in result["parse_errors"].items():
        lines.append(f"      {count}x parse: {reason}")
    for reason, count in result["illegal_reasons"].items():
        lines.append(f"      {count}x illegal: {reason}")
    return "\n".join(lines)


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packets", required=True, help="a probe run's packets.jsonl")
    parser.add_argument("--harness", default="h0", help="the harness the packets were drawn under")
    # Only to resolve `--harness h0`. A harness read from a file names its own
    # benchmark, and the prompt follows that rather than this.
    add_benchmark_argument(parser)
    parser.add_argument("--k", type=int, default=8, help="samples per packet")
    parser.add_argument("--limit", type=int, default=0, help="cap on packets used; 0 for all")
    parser.add_argument("--editor-model-path", default="", help="a checkpoint; empty for base weights")
    parser.add_argument("--editor-renderer", default=EDITOR_MODEL.renderer_name)
    parser.add_argument("--editor-temperature", type=float, default=1.0)
    parser.add_argument("--editor-max-tokens", type=int, default=EDITOR_MODEL.max_tokens_per_turn)
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    spec = load_harness(args.harness, args.benchmark)
    packets = [json.loads(line)["markdown"] for line in Path(args.packets).open() if line.strip()]
    if args.limit:
        packets = packets[: args.limit]
    if not packets:
        raise SystemExit(f"no packets in {args.packets}")

    config = TinkerEditorConfig(
        model_path=args.editor_model_path,
        renderer_name=args.editor_renderer,
        temperature=args.editor_temperature,
        max_tokens=args.editor_max_tokens,
    )
    editor = await TinkerEditor.create(config)
    print(f"{len(packets)} packets x k={args.k} = {len(packets) * args.k} samples")
    print(f"  editor {config.describe()}\n")

    gathered = await asyncio.gather(*(editor.propose(messages_for(md, spec), k=args.k) for md in packets))
    proposals = [p for batch in gathered for p in batch]
    result = assess(proposals, spec)
    result["editor"] = config.describe()
    result["packets"] = len(packets)
    result["k"] = args.k

    print(format_assessment(config.name, result))
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=2, ensure_ascii=False))
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))

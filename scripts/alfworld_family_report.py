"""Break an ALFWorld eval down by task family, the way the ALFWorld literature reports it.

    python -m scripts.alfworld_family_report runs/duet_alfworld/c0_eval
    python -m scripts.alfworld_family_report runs/baseline_alfworld_valid200 runs/duet_alfworld/c0_eval

Each positional argument is either a directory holding `trajectories.jsonl` or the
jsonl itself. Two or more runs print side by side with per-family deltas.

`trajectories.jsonl` records `goal_index`, which is the frozen global `game_index`
from `data/alfworld/processed/games.jsonl`, so the family comes from a join and no
episode has to be replayed. Nothing here reads the harness or the policy: this is
a re-description of results that already exist on disk.

Two aggregates, because they answer different questions and disagree whenever the
families are unbalanced -- and in `valid[0:200]` they are, 19 to 46:

  All (micro)  successes / tasks over every episode, pooling families. This is the
               task-level micro-average that ALFWorld papers print as `All`, and
               it is the number to compare against a headline success rate.
  Macro        the unweighted mean of the six family rates. It answers "how does
               the agent do on a typical family" and lets a 19-task family move it
               as much as a 46-task one, so it is reported beside All rather than
               instead of it.

Per-family counts are small, so each rate carries a Wilson 95% interval. At ~33
tasks a family, that interval is roughly +/-17 points: most apparent gaps between
families, and most per-family changes between two runs, are not resolvable at this
sample size. The intervals are printed to keep that from being read as signal.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from duet.envs.alfworld.tasks import all_games

#: Canonical order and short labels for the six official families. The order is
#: the ALFWorld paper's, not alphabetical, so a printed row lines up with tables
#: elsewhere in the literature.
FAMILIES: tuple[tuple[str, str], ...] = (
    ("pick_and_place_simple", "Pick"),
    ("pick_clean_then_place_in_recep", "Clean"),
    ("pick_heat_then_place_in_recep", "Heat"),
    ("pick_cool_then_place_in_recep", "Cool"),
    ("look_at_obj_in_light", "Look"),
    ("pick_two_obj_and_place", "Pick2"),
)
SHORT = dict(FAMILIES)

Z95 = 1.959963984540054


def wilson(successes: int, n: int, z: float = Z95) -> tuple[float, float]:
    """95% Wilson score interval, which stays inside [0, 1] at small n."""
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z / denom * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (max(0.0, centre - half), min(1.0, centre + half))


def load_trajectories(path: Path) -> list[dict[str, Any]]:
    jsonl = path / "trajectories.jsonl" if path.is_dir() else path
    if not jsonl.exists():
        raise SystemExit(f"no trajectories at {jsonl}")
    with jsonl.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def summarise(rows: list[dict[str, Any]], games: dict[int, dict[str, Any]]) -> dict[str, Any]:
    unknown = [r for r in rows if int(r["goal_index"]) not in games]
    if unknown:
        raise SystemExit(
            f"{len(unknown)} episodes carry a goal_index absent from the frozen game "
            f"table; the run and data/alfworld/processed/games.jsonl disagree"
        )

    per_family: dict[str, dict[str, Any]] = {}
    for name, _ in FAMILIES:
        per_family[name] = {"n": 0, "successes": 0, "end_reasons": {}}

    for row in rows:
        family = games[int(row["goal_index"])]["task_type"]
        # A family outside the official six means the frozen table drifted; the
        # prepare script filters to those six, so this should be unreachable.
        bucket = per_family.setdefault(family, {"n": 0, "successes": 0, "end_reasons": {}})
        bucket["n"] += 1
        bucket["successes"] += 1 if row.get("success") else 0
        reason = row.get("end_reason") or "none"
        bucket["end_reasons"][reason] = bucket["end_reasons"].get(reason, 0) + 1

    for bucket in per_family.values():
        n, s = bucket["n"], bucket["successes"]
        bucket["success_rate"] = (s / n) if n else 0.0
        bucket["ci95"] = wilson(s, n)

    total_n = sum(b["n"] for b in per_family.values())
    total_s = sum(b["successes"] for b in per_family.values())
    seen = [b for b in per_family.values() if b["n"]]

    return {
        "per_family": per_family,
        "all_micro": {
            "n": total_n,
            "successes": total_s,
            "success_rate": (total_s / total_n) if total_n else 0.0,
            "ci95": wilson(total_s, total_n),
        },
        "macro": {
            "families": len(seen),
            "success_rate": (sum(b["success_rate"] for b in seen) / len(seen)) if seen else 0.0,
        },
    }


def pct(x: float) -> str:
    return f"{100 * x:5.1f}"


def print_single(label: str, summary: dict[str, Any]) -> None:
    w = 38  # fits the longest label, `Clean (pick_clean_then_place_in_recep)`
    print(f"\n=== {label} ===")
    print(f"{'family':<{w}} {'n':>4} {'succ':>5} {'rate%':>7}   {'Wilson 95%':>15}")
    for name, short in FAMILIES:
        b = summary["per_family"][name]
        if not b["n"]:
            continue
        lo, hi = b["ci95"]
        print(
            f"{short + ' (' + name + ')':<{w}}"
            + f" {b['n']:>4} {b['successes']:>5} {pct(b['success_rate']):>7}"
            + f"   [{pct(lo)},{pct(hi)} ]"
        )
    a = summary["all_micro"]
    lo, hi = a["ci95"]
    print("-" * (w + 36))
    print(
        f"{'All (task-level micro-average)':<{w}} {a['n']:>4} {a['successes']:>5} "
        f"{pct(a['success_rate']):>7}   [{pct(lo)},{pct(hi)} ]"
    )
    m = summary["macro"]
    label_macro = f"Macro (mean of {m['families']} families)"
    print(f"{label_macro:<{w}} {'':>4} {'':>5} {pct(m['success_rate']):>7}")


def print_compare(labels: list[str], summaries: list[dict[str, Any]]) -> None:
    # A delta column only earns its space for a straight two-run comparison; a
    # sweep across checkpoints is read down the columns instead.
    delta = len(labels) == 2
    col = max(9, min(16, max(len(lab) for lab in labels) + 2))
    lead = 24

    # Run names differ at the tail far more often than at the head, so a long one
    # keeps its end; letting the column grow instead makes a nine-checkpoint
    # sweep too wide to read across.
    def head_label(lab: str) -> str:
        return lab if len(lab) <= col - 1 else "~" + lab[-(col - 2):]

    print("\n=== per-family success rate (%) ===")
    head = f"{'family':<{lead}}" + "".join(f"{head_label(lab):>{col}}" for lab in labels)
    if delta:
        head += f"{'delta':>9}"
    print(head)

    def row_for(label: str, rates: list[float]) -> str:
        row = f"{label:<{lead}}" + "".join(f"{pct(r):>{col}}" for r in rates)
        if delta:
            row += f"{100 * (rates[1] - rates[0]):>+9.1f}"
        return row

    for name, short in FAMILIES:
        buckets = [s["per_family"][name] for s in summaries]
        if not any(b["n"] for b in buckets):
            continue
        label = f"{short:<8}n={buckets[0]['n']}"
        print(row_for(label, [b["success_rate"] for b in buckets]))

    print("-" * (lead + col * len(labels) + (9 if delta else 0)))
    print(row_for("All (micro)", [s["all_micro"]["success_rate"] for s in summaries]))
    print(row_for("Macro", [s["macro"]["success_rate"] for s in summaries]))


def print_end_reasons(label: str, summary: dict[str, Any]) -> None:
    print(f"\n=== {label}: why episodes ended, by family ===")
    reasons: list[str] = []
    for name, _ in FAMILIES:
        for reason in summary["per_family"][name]["end_reasons"]:
            if reason not in reasons:
                reasons.append(reason)
    w = max((len(r) for r in reasons), default=8) + 3
    print(f"{'family':<8}" + "".join(f"{r:>{w}}" for r in reasons))
    for name, short in FAMILIES:
        b = summary["per_family"][name]
        if not b["n"]:
            continue
        print(f"{short:<8}" + "".join(f"{b['end_reasons'].get(r, 0):>{w}}" for r in reasons))


def discover_evals(root: Path) -> list[tuple[str, Path]]:
    """Checkpoint evals of a loop run, in the order the loop wrote them.

    The loop measures once before training (`c0_eval`) and twice a round, after
    phase-e and after phase-p, so the sweep is the training trajectory read left
    to right. A round still in flight simply has fewer directories.
    """
    found: list[tuple[str, Path]] = []
    c0 = root / "c0_eval"
    if (c0 / "trajectories.jsonl").exists():
        found.append(("C_0", c0))
    for round_dir in sorted(root.glob("round-*")):
        try:
            t = int(round_dir.name.split("-")[1])
        except (IndexError, ValueError):
            continue
        for stage, tag in (("eval_e", "E"), ("eval_p", "P")):
            d = round_dir / stage
            if (d / "trajectories.jsonl").exists():
                found.append((f"r{t}-{tag}", d))
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "runs", nargs="*", help="eval dirs holding trajectories.jsonl, or the jsonl itself"
    )
    parser.add_argument(
        "--sweep",
        metavar="LOOP_DIR",
        help="a duet loop output dir; reports every checkpoint eval under it in order",
    )
    parser.add_argument("--end-reasons", action="store_true", help="also print end_reason counts per family")
    parser.add_argument("--json", dest="json_out", help="write the full breakdown here")
    args = parser.parse_args()

    if not args.runs and not args.sweep:
        parser.error("give at least one eval dir, or --sweep a loop output dir")

    games = all_games()
    targets: list[tuple[str, Path]] = []
    if args.sweep:
        targets = discover_evals(Path(args.sweep))
        if not targets:
            raise SystemExit(f"no checkpoint evals under {args.sweep} yet")
    for raw in args.runs:
        path = Path(raw)
        targets.append((path.name if path.is_dir() else path.parent.name, path))

    labels: list[str] = []
    summaries: list[dict[str, Any]] = []
    for label, path in targets:
        labels.append(label)
        summaries.append(summarise(load_trajectories(path), games))

    # A sweep is already a table; printing a full block per checkpoint on top of
    # it buries the trend it exists to show.
    if not args.sweep or len(summaries) == 1:
        for label, summary in zip(labels, summaries):
            print_single(label, summary)
    if len(summaries) > 1:
        print_compare(labels, summaries)
    if args.end_reasons:
        for label, summary in zip(labels, summaries):
            print_end_reasons(label, summary)

    print(
        "\nnote: ~33 tasks a family puts a Wilson 95% interval near +/-17 points, so "
        "family-to-family gaps and per-family deltas are mostly not resolvable here; "
        "All (micro) over all tasks is the number with usable precision."
    )

    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(
                {
                    "runs": [
                        {"label": lab, "breakdown": summ} for lab, summ in zip(labels, summaries)
                    ],
                    "families": [{"task_type": n, "short": s} for n, s in FAMILIES],
                },
                indent=2,
            )
            + "\n"
        )
        print(f"wrote {out}")


if __name__ == "__main__":
    main()

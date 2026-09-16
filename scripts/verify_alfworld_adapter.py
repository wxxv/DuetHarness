"""Check the ALFWorld adapter against live games, using the expert walkthroughs.

The unit tests pin the action language against admissible sets copied out of real
games. That leaves one thing unproven: whether those copies still describe the
games. This script closes the loop by replaying frozen expert walkthroughs
through the adapter and asserting, at every step, that

* the expert's own action is in the game's admissible set -- if it is not, our
  reading of the interface is wrong, not the expert's;
* `parse_action` returns that action unchanged, and still returns it when it
  arrives wrapped in the prose a model would add;
* the episode ends with `won`, so the reward the adapter calls success is the one
  the game awards;
* every admissible command survives being fitted to the tightest `max_obs_chars`
  the editor could set, since the protocol tells the policy to choose from that
  list and a truncated list would break the contract silently.

Runs in the `alfworld` conda env. Exits non-zero on the first contract failure.
"""

from __future__ import annotations

import argparse
import statistics
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from probe_alfworld_env import ALFWORLD_DATA_ROOT, load_records, make_env

from duet.envs.alfworld.adapter import (
    ALFWorldAdapter,
    episode_phase,
    parse_action,
    render_observation,
)
from duet.envs.alfworld.types import Observation
from duet.harness.hooks import param_specs

#: How a model might wrap the command, applied to every expert action.
WRAPPERS = (
    "{a}",
    "Action: {a}",
    "> {a}",
    "```\n{a}\n```",
    "I will {a}.",
    "Let me think about where to look.\n{a}",
)


def family(game_id: str) -> str:
    return game_id.split("/")[1].split("-")[0]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="train_rl")
    parser.add_argument("--per-family", type=int, default=5, help="games sampled per task family")
    parser.add_argument("--max-steps", type=int, default=50)
    args = parser.parse_args()

    adapter = ALFWorldAdapter()
    # The tightest budget the editor can set, not the default: if a rendering can
    # overrun that, some reachable `set_param` truncates the admissible list.
    _kind, floor, _high, default = param_specs("alfworld")["max_obs_chars"]

    records = load_records(args.split)
    chosen: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        bucket = chosen[family(record["game_id"])]
        if len(bucket) < args.per_family:
            bucket.append(record)

    failures: list[str] = []
    rendered_lengths: list[int] = []
    admissible_sizes: list[int] = []
    phase_counts: defaultdict[str, int] = defaultdict(int)
    games = steps = 0

    for fam in sorted(chosen):
        for record in chosen[fam]:
            games += 1
            env = make_env(ALFWORLD_DATA_ROOT / record["game_file"], max_steps=args.max_steps)
            text, infos = env.reset()
            observation = Observation(
                text=text[0], admissible=list(infos["admissible_commands"][0])
            )
            won = False

            for action in record["walkthrough"]:
                steps += 1
                action = " ".join(action.strip().lower().split())

                if not adapter.is_admissible(action, observation):
                    failures.append(
                        f"{record['game_id']}: expert action {action!r} is not admissible; "
                        f"game offers {observation.admissible[:6]}"
                    )
                    break

                for wrapper in WRAPPERS:
                    parsed = parse_action(wrapper.format(a=action))
                    if parsed != action:
                        failures.append(
                            f"{record['game_id']}: {wrapper.format(a='<action>')!r} parsed "
                            f"{action!r} as {parsed!r}"
                        )

                rendered = render_observation(observation)
                rendered_lengths.append(len(rendered))
                # Whatever the budget does to the prose, every command must stay.
                squeezed = render_observation(observation, max_chars=floor)
                missing = [c for c in observation.admissible if c not in squeezed]
                if missing:
                    failures.append(
                        f"{record['game_id']}: fitting to {floor} chars dropped "
                        f"{len(missing)} command(s), e.g. {missing[0]!r}"
                    )
                admissible_sizes.append(len(observation.admissible))
                phase_counts[episode_phase(observation)] += 1

                text, _, done, infos = env.step([action])
                observation = Observation(
                    text=text[0], admissible=list(infos["admissible_commands"][0])
                )
                won = bool(infos["won"][0])
                if done[0]:
                    break

            if not won:
                failures.append(f"{record['game_id']}: expert walkthrough did not win")
            elif not adapter.is_success(1.0):
                failures.append("adapter.is_success(1.0) is False")
            env.close()

    print(f"games {games}   expert steps {steps}   families {len(chosen)}")
    print(f"admissible per turn: min {min(admissible_sizes)}  "
          f"median {statistics.median(admissible_sizes):.0f}  max {max(admissible_sizes)}")
    print(f"rendered observation chars: min {min(rendered_lengths)}  "
          f"median {statistics.median(rendered_lengths):.0f}  max {max(rendered_lengths)}")
    over = sum(1 for n in rendered_lengths if n > floor)
    print(f"  over the tightest max_obs_chars the editor can set ({floor}): "
          f"{over} of {len(rendered_lengths)} ({over / len(rendered_lengths):.2%});"
          f" default is {default}")
    print(f"phases seen: {dict(sorted(phase_counts.items()))}")

    if failures:
        print(f"\nFAIL ({len(failures)}):")
        for line in failures[:20]:
            print(f"  - {line}")
        if len(failures) > 20:
            print(f"  ... and {len(failures) - 20} more")
        return 1
    print("\nOK: every expert action was admissible, parsed verbatim through every wrapper, "
          "and every walkthrough won")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

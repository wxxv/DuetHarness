"""Write a harness to JSON, and show what the editor will be asked to edit.

    python -m duet.scripts.dump_harness --harness h0 --out runs/h0.json

The JSON here is the exact object the editor sees and patches, so eyeballing it
is the cheapest way to check that a hook's intent survived the sandbox's subset.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from duet.envs.registry import add_benchmark_argument
from duet.harness.hooks import EFFECT_KINDS, HOOK_NAMES, param_specs
from duet.harness.runtime import HarnessRuntime
from duet.harness.spec import HarnessSpec
from duet.phase_e.score import load_harness


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--harness", default="h0", help="'h0', 'empty', or a path to a harness JSON")
    add_benchmark_argument(parser)
    parser.add_argument("--out", default=None)
    parser.add_argument("--show-action-space", action="store_true")
    args = parser.parse_args()

    spec: HarnessSpec = load_harness(args.harness, args.benchmark)

    # Compiling proves every hook is installable before anything is written.
    runtime = HarnessRuntime(spec)
    print(f"{spec.name} ({spec.fingerprint()}): {len(spec.hooks)} hooks, lineage {list(spec.lineage)}")
    for hook in HOOK_NAMES:
        installed = [entry.hook_id for entry in spec.hooks_for(hook)]
        marker = "yes" if runtime.has_hooks(hook) else " no"
        print(f"  {marker}  {hook:<20} {installed}")

    if args.show_action_space:
        print("\neffects available per hook")
        for hook in HOOK_NAMES:
            print(f"  {hook:<20} {sorted(EFFECT_KINDS[hook])}")
        print("\ntunable params (type, min, max, default)")
        for name, (kind, low, high, default) in param_specs(spec.benchmark).items():
            print(f"  {name:<26} {kind.__name__:<5} [{low}, {high}] default {default}")

    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(spec.to_json())
        print(f"\nwrote {path}")
    else:
        print("\n" + spec.to_json())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

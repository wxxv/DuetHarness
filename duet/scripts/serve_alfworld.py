"""Launch the ALFWorld env service.

    python -m duet.scripts.serve_alfworld --slots 16 --port 8732

Run this in the `alfworld` conda env, not the training env.

There is deliberately no `--env-workers` knob. TextWorld keeps a module-level
PDDL parser, so a second concurrent call corrupts it and takes the process down
(reproduce with `scripts/measure_alfworld_concurrency.py`); the backend serialises
every env call and that is not negotiable. Throughput comes from replicas instead -- another port, and
point the loop at both with DUET_ALFWORLD_SERVICE_URLS.

Fast Downward copies `libdownward.so` into a `tempfile.TemporaryDirectory` on
every game load. On a shared machine that directory is `/tmp` on the system
disk, which fills independently of a data volume. `--tmp` (and `TMPDIR`) must be set
before the app is imported, so the default is `$HOME/tmp/alfworld`.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path


def default_tmp_dir() -> Path:
    raw = os.environ.get("DUET_ALFWORLD_TMP") or os.environ.get("TMPDIR")
    if raw:
        return Path(raw)
    return Path.home() / "tmp" / "alfworld"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8732)
    parser.add_argument(
        "--slots",
        type=int,
        default=16,
        help="concurrent episode leases; each holds a loaded game, so this bounds "
        "memory as well as queue depth",
    )
    parser.add_argument(
        "--lease-ttl",
        type=float,
        default=600.0,
        help="idle seconds before a lease is reclaimed as abandoned",
    )
    parser.add_argument(
        "--tmp",
        default=str(default_tmp_dir()),
        help="directory Fast Downward copies libdownward.so into; defaults to "
        "$HOME/tmp/alfworld so a full system disk cannot abort rollouts",
    )
    args = parser.parse_args()

    tmp = Path(args.tmp).expanduser().resolve()
    tmp.mkdir(parents=True, exist_ok=True)
    # tempfile.TemporaryDirectory reads these at call time; set them before the
    # app (and thus TextWorld) is imported.
    os.environ["TMPDIR"] = str(tmp)
    os.environ["TMP"] = str(tmp)
    os.environ["TEMP"] = str(tmp)
    os.environ["DUET_ALFWORLD_SLOTS"] = str(args.slots)
    os.environ["DUET_ALFWORLD_LEASE_TTL"] = str(args.lease_ttl)

    import uvicorn

    # One worker per process: uvicorn's --workers forks, and each fork would need
    # its own games anyway. Replicas are separate ports, started separately.
    uvicorn.run(
        "duet.envs.alfworld.service:app",
        host=args.host,
        port=args.port,
        workers=1,
        log_level="info",
        timeout_keep_alive=120,
    )


if __name__ == "__main__":
    main()

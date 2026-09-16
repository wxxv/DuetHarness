"""Launch the DBBench env service.

    python -m duet.scripts.serve_dbbench --slots 32 --port 8733

Default engine is SQLite (one in-memory database per episode). Point
`DUET_DBBENCH_MYSQL_*` at a shared server and pass `--engine mysql` to grade
mutations the way AgentBench does.
"""

from __future__ import annotations

import argparse
import os


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8733)
    parser.add_argument("--slots", type=int, default=32, help="concurrent episode leases")
    parser.add_argument(
        "--lease-ttl",
        type=float,
        default=600.0,
        help="idle seconds before a lease is reclaimed as abandoned",
    )
    parser.add_argument(
        "--engine",
        choices=("sqlite", "mysql"),
        default="sqlite",
        help="sqlite is zero-config; mysql needs DUET_DBBENCH_MYSQL_*",
    )
    args = parser.parse_args()

    os.environ["DUET_DBBENCH_SLOTS"] = str(args.slots)
    os.environ["DUET_DBBENCH_LEASE_TTL"] = str(args.lease_ttl)
    os.environ["DUET_DBBENCH_ENGINE"] = args.engine

    import uvicorn

    uvicorn.run(
        "duet.envs.dbbench.service:app",
        host=args.host,
        port=args.port,
        workers=1,
        log_level="info",
        timeout_keep_alive=120,
    )


if __name__ == "__main__":
    main()

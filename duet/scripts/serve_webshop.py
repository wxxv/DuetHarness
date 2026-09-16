"""Launch the WebShop env service.

    python -m duet.scripts.serve_webshop --slots 8 --port 8731

A second service for the multi-process fallback is just another port; point the
loop at both with DUET_ENV_SERVICE_URLS.
"""

from __future__ import annotations

import argparse
import os


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8731)
    parser.add_argument("--slots", type=int, default=32, help="concurrent episode leases")
    parser.add_argument(
        "--env-workers",
        type=int,
        default=1,
        help="concurrent env calls; WebShop steps contend rather than overlap, so "
        "more than one measurably slows the environment down",
    )
    parser.add_argument(
        "--num-products",
        type=int,
        default=None,
        help="restrict the catalogue (smoke runs only; goals shrink with it)",
    )
    args = parser.parse_args()

    os.environ["DUET_ENV_SLOTS"] = str(args.slots)
    os.environ["DUET_ENV_WORKERS"] = str(args.env_workers)
    if args.num_products is not None:
        os.environ["DUET_ENV_NUM_PRODUCTS"] = str(args.num_products)

    import uvicorn

    # A single worker is mandatory: the 14GB catalogue lives in this process and
    # cannot be shared across forks once refcounting breaks copy-on-write.
    uvicorn.run(
        "duet.envs.webshop.service:app",
        host=args.host,
        port=args.port,
        workers=1,
        log_level="info",
        timeout_keep_alive=120,
    )


if __name__ == "__main__":
    main()

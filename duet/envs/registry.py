"""What `--benchmark` resolves to.

Every entry point takes a benchmark name and looks the rest up here, so adding a
benchmark is one entry in `_BUILDERS` rather than an edit in each of the ten
scripts that open a split or an env client. That indirection exists for a
concrete reason beyond tidiness: the split names differ per benchmark -- WebShop
partitions into `dev`/`test`, ALFWorld into `valid`/`test_seen`/`test_unseen` --
so `--split` cannot be validated against a module-level constant without one
benchmark silently accepting the other's vocabulary.

Benchmarks are built lazily and cached. Importing this module must not import
either benchmark's client: the ALFWorld one needs the `alfworld` package, which
lives in a separate conda environment, and a top-level import would make every
WebShop run depend on it.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Callable, Protocol

#: Default when a caller does not say. WebShop is the benchmark the finished runs
#: under `runs/` were measured on, so leaving it implicit keeps their recorded
#: commands reproducible verbatim.
DEFAULT_BENCHMARK = "webshop"


class Task(Protocol):
    """The task fields the shared rollout path may read.

    Both benchmarks' `TaskRef` satisfies this. Anything richer -- WebShop's page
    vocabulary, ALFWorld's game file -- is the benchmark's own business and is
    reached through the concrete type, not through this protocol.
    """

    goal_index: int
    instruction_text: str
    split: str


@dataclass(frozen=True)
class RoundShape:
    """How large one round of Algorithm 1 is on this benchmark.

    These are not four independent knobs. `batch_size` is fixed by the
    benchmark's within-task reward noise, `packets` by what the RL pool can
    supply without reuse and by what a round may cost, and `bundle_size` only
    divides `packets`. They live here, attached to the benchmark, rather than as
    argparse defaults, because a default is silent: `--benchmark alfworld` would
    otherwise inherit a `|B|` justified by a calibration run on WebShop.
    """

    #: $|B|$: tasks in an evidence batch, and in the transfer batch paired with
    #: it. Fixed by calibration. A patch's paired reward carries a noise SD of
    #: $\\sigma_w\\sqrt{1/2|B|}$, and the pilot puts the median real effect of a
    #: patch at 0.0714, so $|B|$ has to be large enough to keep the first under
    #: the second -- below that the editor's GRPO group ranks mostly noise.
    batch_size: int
    #: Paired batches per block. Each is one GRPO group of $K$ proposals, so
    #: this is how many groups the editor trains on in a round, and (with
    #: `batch_size`) what the round costs: $2|B|\\,\\mathrm{packets}\\,(1+K)$
    #: episodes, the $1$ being the shared unpatched baseline.
    packets: int
    #: Packets sharing one editor optimiser step. Purely a division of
    #: `packets`: it trades the number of gradient steps in a round against how
    #: many proposals each one averages over.
    bundle_size: int
    #: The split $J_{\\mathrm{val}}$ is measured on for checkpoint selection.
    val_split: str


#: WebShop's, as run. $\\sigma_w=0.2672$ on the $h_0$ pilot puts a patch's paired
#: noise at 0.0472 against the 0.0714 signal, and the round's 256 tasks divide
#: the 5,294-task RL pool into twenty blocks, so $T=10$ never reuses one.
_WEBSHOP_ROUND = RoundShape(batch_size=16, packets=8, bundle_size=4, val_split="dev")

#: ALFWorld's, as run. $\\sigma_w=0.4027$ here, half
#: again WebShop's, so $|B|$ *cannot* drop: at 16 the paired noise is 0.0712,
#: level with the signal, and at 8 it would be 0.1007 and the editor's group
#: would be ranked mostly by luck. What gives instead is `packets`, and the
#: binding constraint on it is the pool: ALFWorld's is 1,777 against WebShop's
#: 5,294, so eight packets would exhaust it in six blocks and start reusing
#: tasks at round 7. Four leaves thirteen blocks, and halves the round to 1,152
#: episodes -- the same cost $|B|=8$ would have bought, paid in editor proposals
#: per round rather than in the quality of each proposal's reward.
#:
#: `bundle_size` is halved with `packets` so the round is still two even
#: optimiser steps of two packets. Left at 4 it would collapse to a single step
#: holding every packet the round has.
_ALFWORLD_ROUND = RoundShape(batch_size=16, packets=4, bundle_size=2, val_split="valid")

#: DBBench's. Reward is binary like ALFWorld, so $|B|$ stays at 16. The RL pool
#: is 2,316 tasks -- 72 paired batches of 16 -- and four packets leave eighteen
#: unused blocks, so $T=10$ never reuses one. `valid` is the 200-task selection
#: split (official Dev 60 plus 140 stratified pool extras).
_DBBENCH_ROUND = RoundShape(batch_size=16, packets=4, bundle_size=2, val_split="valid")


@dataclass(frozen=True)
class Benchmark:
    name: str
    #: Valid `--split` values, in the order the protocol assigns them roles.
    split_names: tuple[str, ...]
    load_split: Callable[[str], tuple[Task, ...]]
    load_gold_records: Callable[[str], list[dict[str, Any]]]
    #: Opens an async context manager yielding the env client for one run.
    open_client: Callable[[], Any]
    service_url: Callable[[], str]
    #: The size of one round here. Entry points read their `--batch-size`,
    #: `--packets`, `--bundle-size` and `--val-split` defaults off this.
    round_shape: RoundShape
    #: The `BenchmarkAdapter` for this benchmark, or None while it is unbuilt.
    #: An episode reads its adapter off the env client, so this field is for the
    #: callers that need the action language *without* opening a session --
    #: documenting the editor's action space, mainly.
    adapter: Any = None

    def check_split(self, split: str) -> str:
        """Validate a split name against this benchmark, for early CLI failure."""
        if split not in self.split_names:
            raise ValueError(
                f"{self.name} has no split {split!r}; expected one of {', '.join(self.split_names)}"
            )
        return split


def _webshop() -> Benchmark:
    from duet.config import webshop_service_url
    from duet.envs.webshop.adapter import WebShopAdapter
    from duet.envs.webshop.client import WebShopClient
    from duet.envs.webshop.tasks import SPLIT_NAMES, load_gold_records, load_split

    return Benchmark(
        name="webshop",
        split_names=SPLIT_NAMES,
        load_split=load_split,
        load_gold_records=load_gold_records,
        open_client=WebShopClient,
        service_url=webshop_service_url,
        round_shape=_WEBSHOP_ROUND,
        adapter=WebShopAdapter(),
    )


def _alfworld() -> Benchmark:
    from duet.config import alfworld_service_url
    from duet.envs.alfworld.adapter import ALFWorldAdapter
    from duet.envs.alfworld.client import ALFWorldClient
    from duet.envs.alfworld.tasks import SPLIT_NAMES, load_gold_records, load_split

    return Benchmark(
        name="alfworld",
        split_names=SPLIT_NAMES,
        load_split=load_split,
        load_gold_records=load_gold_records,
        open_client=ALFWorldClient,
        service_url=alfworld_service_url,
        round_shape=_ALFWORLD_ROUND,
        adapter=ALFWorldAdapter(),
    )


def _dbbench() -> Benchmark:
    from duet.config import dbbench_service_url
    from duet.envs.dbbench.adapter import DBBenchAdapter
    from duet.envs.dbbench.client import DBBenchClient
    from duet.envs.dbbench.tasks import SPLIT_NAMES, load_gold_records, load_split

    return Benchmark(
        name="dbbench",
        split_names=SPLIT_NAMES,
        load_split=load_split,
        load_gold_records=load_gold_records,
        open_client=DBBenchClient,
        service_url=dbbench_service_url,
        round_shape=_DBBENCH_ROUND,
        adapter=DBBenchAdapter(),
    )


_BUILDERS: dict[str, Callable[[], Benchmark]] = {
    "webshop": _webshop,
    "alfworld": _alfworld,
    "dbbench": _dbbench,
}

#: For `choices=` on `--benchmark`.
BENCHMARK_NAMES = tuple(_BUILDERS)


@lru_cache(maxsize=None)
def get_benchmark(name: str = DEFAULT_BENCHMARK) -> Benchmark:
    try:
        build = _BUILDERS[name]
    except KeyError:
        raise ValueError(
            f"unknown benchmark {name!r}, expected one of {', '.join(BENCHMARK_NAMES)}"
        ) from None
    return build()


def add_benchmark_argument(parser: Any) -> None:
    """Add `--benchmark` uniformly, so no entry point drifts on the default."""
    parser.add_argument(
        "--benchmark",
        choices=BENCHMARK_NAMES,
        default=DEFAULT_BENCHMARK,
        help=f"which benchmark to run against (default: {DEFAULT_BENCHMARK})",
    )


__all__ = [
    "BENCHMARK_NAMES",
    "DEFAULT_BENCHMARK",
    "Benchmark",
    "RoundShape",
    "Task",
    "add_benchmark_argument",
    "get_benchmark",
]

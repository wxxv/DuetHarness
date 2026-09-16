"""Paths, service endpoints and model identities shared by both halves of the system.

Importable from either conda env: stdlib only.
"""

from __future__ import annotations

import fcntl
import os
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

RUNS_ROOT = REPO_ROOT / "runs"

WEBSHOP_DATA_ROOT = REPO_ROOT / "data" / "webshop"
WEBSHOP_SPLITS_DIR = WEBSHOP_DATA_ROOT / "splits"
WEBSHOP_PROCESSED_DIR = WEBSHOP_DATA_ROOT / "processed"
WEBSHOP_REPO = REPO_ROOT / "third_party" / "WebShop"

ALFWORLD_DATA_ROOT = REPO_ROOT / "data" / "alfworld"
ALFWORLD_SPLITS_DIR = ALFWORLD_DATA_ROOT / "splits"
ALFWORLD_PROCESSED_DIR = ALFWORLD_DATA_ROOT / "processed"
ALFWORLD_RAW_DIR = ALFWORLD_DATA_ROOT / "raw"

DBBENCH_DATA_ROOT = REPO_ROOT / "data" / "dbbench"
DBBENCH_SPLITS_DIR = DBBENCH_DATA_ROOT / "splits"
DBBENCH_PROCESSED_DIR = DBBENCH_DATA_ROOT / "processed"
DBBENCH_RAW_DIR = DBBENCH_DATA_ROOT / "raw"

# WebShop's own `random.seed(233); random.shuffle(goals)` in SimServer. Product
# prices are drawn from the same unseeded RNG upstream of that call, so the seed
# has to be re-applied before the server is constructed or the frozen
# price_upper in goals.jsonl stops matching the live environment.
GOAL_SEED = 233

# ALFWorld needs no counterpart to GOAL_SEED: the goal text is compiled into each
# game.tw-pddl, `goal_desc_human_anns_prob` defaults to 0, and AlfredTWEnv
# ignores it.

DEFAULT_WEBSHOP_SERVICE_URL = "http://127.0.0.1:8731"
DEFAULT_ALFWORLD_SERVICE_URL = "http://127.0.0.1:8732"
DEFAULT_DBBENCH_SERVICE_URL = "http://127.0.0.1:8733"


def webshop_service_url() -> str:
    return os.environ.get("DUET_ENV_SERVICE_URL", DEFAULT_WEBSHOP_SERVICE_URL)


def alfworld_service_url() -> str:
    return os.environ.get("DUET_ALFWORLD_SERVICE_URL", DEFAULT_ALFWORLD_SERVICE_URL)


def dbbench_service_url() -> str:
    return os.environ.get("DUET_DBBENCH_SERVICE_URL", DEFAULT_DBBENCH_SERVICE_URL)


def claim_output_dir(out_dir: Path):
    """Fail fast if another process is already writing to `out_dir`.

    A run rewrites its artefacts in place, so two sharing a directory leave one
    set of results silently overwritten by the other -- and both kinds of run
    that use this pay real money for the results they would be discarding: a
    probe holds env slots, a training run holds a Tinker session. Returning the
    handle keeps the lock held for the life of the process.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    handle = (out_dir / ".lock").open("w")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        handle.close()
        raise SystemExit(f"another run already holds {out_dir}; pass a different --out") from exc
    return handle


@dataclass(frozen=True)
class ModelConfig:
    """Which base model the policy runs on, and how messages are tokenised.

    `renderer_name` matters beyond tokenisation: Qwen3.5 is a hybrid reasoning
    model that thinks by default, and a WebShop episode would pay for that
    chain-of-thought on every one of its ten-plus turns. The disable-thinking
    renderer prefills an empty think block, which is what keeps multi-turn
    episodes affordable.

    `max_context_tokens` sits below the model's 64K window by the per-turn
    completion budget, so a prompt that just fits still leaves room to answer.
    """

    base_model: str = "Qwen/Qwen3.5-9B"
    renderer_name: str = "qwen3_5_disable_thinking"
    context_window: int = 65_536
    temperature: float = 1.0
    max_tokens_per_turn: int = 256

    @property
    def max_context_tokens(self) -> int:
        return self.context_window - self.max_tokens_per_turn - 64


# Tinker list prices for the policy model, USD per million tokens, as published
# on tinker-docs under Models & Pricing (rates effective 2026-07-17). Prefill is
# the prompt, and a cache hit is 80% off -- which matters more here than in most
# workloads, because a WebShop episode resends its whole growing history on every
# turn, so the cache hit rate is the dominant lever on what a rollout costs.
TINKER_PRICE_PROMPT_PER_MTOK = 0.66
TINKER_PRICE_CACHED_PROMPT_PER_MTOK = 0.132
TINKER_PRICE_COMPLETION_PER_MTOK = 1.995
TINKER_PRICE_TRAIN_PER_MTOK = 1.463

POLICY_MODEL = ModelConfig()

#: The editor starts from the same base model as the policy but must not share
#: its renderer. The disable-thinking renderer ends a
#: generation prompt with an already-closed empty `<think>` block, so a model
#: trained on demonstrations that open with `<think>` has no place to put its
#: reasoning at sampling time and skips straight to the patch -- the training
#: signal for the reasoning half is simply discarded. The editor pays that cost
#: once per packet rather than once per turn, so it can afford to think.
EDITOR_MODEL = ModelConfig(renderer_name="qwen3_5", max_tokens_per_turn=4096)


def load_dotenv(path: Path | None = None) -> None:
    """Populate os.environ from a KEY=VALUE file, without overriding real env vars."""
    path = path or REPO_ROOT / ".env"
    if not path.exists():
        return
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))

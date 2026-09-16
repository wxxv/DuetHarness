"""Launch vLLM for a locally exported DuetHarness policy.

    python -m duet.scripts.serve_local_policy --checkpoint checkpoints/duet_main/BEST
    python -m duet.scripts.serve_local_policy --checkpoint checkpoints/duet_main/BEST --print-only

Must run in a GPU environment that has `vllm` on PATH (the `duet` conda env is
CPU-only on purpose). Default device is GPU 3 -- that card is the one this
machine usually has free. The eval client stays in the `duet` env and talks HTTP.

A merged HF tree is preferred over a live LoRA: Qwen3.5's hybrid modules are not
universally supported by vLLM's LoRA kernels. Merge first with
`python -m duet.scripts.merge_local_policy` if `--enable-lora` fails to start.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
from pathlib import Path

from duet.eval.local_checkpoint import CheckpointError, LocalBundle, resolve_local_checkpoint
from duet.rollout.openai_sampler import DEFAULT_MODEL


def vllm_argv(
    bundle: LocalBundle,
    *,
    host: str,
    port: int,
    max_model_len: int,
    gpu_memory_utilization: float,
    max_num_seqs: int,
    served_model_name: str,
    extra: list[str] | None = None,
) -> list[str]:
    """The argv `vllm serve` should receive. Pure so a test can read it."""
    weights = bundle.weights_dir()
    command = [
        "serve",
        str(weights),
        "--host",
        host,
        "--port",
        str(port),
        "--dtype",
        "bfloat16",
        "--max-model-len",
        str(max_model_len),
        "--gpu-memory-utilization",
        str(gpu_memory_utilization),
        "--max-num-seqs",
        str(max_num_seqs),
        "--enable-prefix-caching",
        "--served-model-name",
        served_model_name,
    ]
    # A merged tree already has the adapter baked in. Adding LoRA on top of that
    # would apply the same update twice.
    if bundle.merged_model is None and bundle.policy_adapter is not None:
        command += [
            "--enable-lora",
            "--lora-modules",
            f"{served_model_name}={bundle.policy_adapter}",
            "--max-lora-rank",
            "32",
        ]
    if extra:
        command += extra
    return command


def find_vllm() -> str:
    override = os.environ.get("VLLM_BIN")
    if override:
        return override
    found = shutil.which("vllm")
    if found:
        return found
    raise SystemExit(
        "vllm is not on PATH. Run this from a GPU env, or set VLLM_BIN to the binary."
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--base-model", default=None)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8100)
    parser.add_argument("--gpu", default="3", help="CUDA_VISIBLE_DEVICES value")
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=65536,
        help="official training used 65536",
    )
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--max-num-seqs", type=int, default=8)
    parser.add_argument("--served-model-name", default=DEFAULT_MODEL)
    parser.add_argument(
        "--print-only",
        action="store_true",
        help="print the command and the resolved bundle, then exit",
    )
    parser.add_argument("extra", nargs=argparse.REMAINDER, help="appended to `vllm serve` after `--`")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    extra = list(args.extra)
    if extra and extra[0] == "--":
        extra = extra[1:]
    try:
        bundle = resolve_local_checkpoint(args.checkpoint, base_model=args.base_model)
        argv = vllm_argv(
            bundle,
            host=args.host,
            port=args.port,
            max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization,
            max_num_seqs=args.max_num_seqs,
            served_model_name=args.served_model_name,
            extra=extra,
        )
    except CheckpointError as exc:
        print(f"refused: {exc}")
        return 2

    binary = "vllm" if args.print_only else find_vllm()
    command = [binary, *argv]
    env_line = f"CUDA_VISIBLE_DEVICES={args.gpu}"
    print(f"checkpoint {bundle.checkpoint_dir}")
    print(f"  tag      {bundle.tag}")
    print(f"  weights  {bundle.weights_dir()}")
    print(f"  adapter  {bundle.policy_adapter or '(base / merged, no LoRA)'}")
    print(f"  harness  {bundle.harness_source}")
    print(f"  listen   http://{args.host}:{args.port}/v1")
    print()
    print(env_line + " " + " ".join(command))
    if args.print_only:
        return 0

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    return int(subprocess.call(command, env=env))


if __name__ == "__main__":
    raise SystemExit(main())

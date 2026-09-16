"""Bake a checkpoint's LoRA into a standalone HF directory.

    CUDA_VISIBLE_DEVICES=3 python -m duet.scripts.merge_local_policy \\
        --checkpoint checkpoints/duet_main/BEST

Merges by tensor name, not through PEFT's module tree. The exported adapters
store keys as `base_model.model.model.language_model...lora_A.weight`; PEFT 0.20
looking at a Qwen3.5 wrap expects `base_model.model.model.layers...lora_A.default`
and silently drops almost every tensor. Adding `B @ A` onto the matching base
weight is the same arithmetic and does not care what the Python modules are called.

Needs `torch` + `safetensors`. A GPU is used when one is visible; the `duet`
env's CPU torch also works, it is just slower. After this finishes,
`serve_local_policy` picks up `merged/` and skips `--enable-lora`.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any

from duet.eval.local_checkpoint import CheckpointError, resolve_local_checkpoint

_LORA_KEY = re.compile(r"^(?P<body>.+)\.lora_(?P<side>A|B)(?:\.default)?\.weight$")
_PEFT_PREFIX = "base_model.model."


class MergeError(RuntimeError):
    """The adapter and the base weights do not name the same tensors."""


def remap_adapter_key(key: str) -> tuple[str, str] | None:
    """`(base weight name, 'A'|'B')` for one exported LoRA tensor, or None."""
    match = _LORA_KEY.match(key)
    if match is None:
        return None
    body = match.group("body")
    if body.startswith(_PEFT_PREFIX):
        body = body[len(_PEFT_PREFIX) :]
    return f"{body}.weight", match.group("side")


def lora_delta(matrix_a, matrix_b, *, alpha: float, rank: int):
    """`B @ A` scaled by `alpha / r` -- the increment that goes onto W."""
    scale = alpha / rank if rank else 0.0
    return matrix_b @ matrix_a * scale


def _delta_for(pair, *, device, dtype, alpha: float, rank: int):
    import torch

    if isinstance(pair, tuple) and pair and pair[0] == "stacked":
        parts = [
            lora_delta(matrix_a.to(device=device, dtype=dtype), matrix_b.to(device=device, dtype=dtype), alpha=alpha, rank=rank)
            for matrix_a, matrix_b in pair[1]
        ]
        return torch.cat(parts, dim=0)
    matrix_a, matrix_b = pair
    return lora_delta(
        matrix_a.to(device=device, dtype=dtype),
        matrix_b.to(device=device, dtype=dtype),
        alpha=alpha,
        rank=rank,
    )


def fuse_qkv_pairs(pairs: dict[str, tuple[Any, Any]], weight_map: dict[str, str]) -> dict[str, tuple[Any, Any]]:
    """Stack split `in_proj_{q,k,v}` LoRAs onto the fused `in_proj_qkv` base weight.

    Qwen3.5 stores one `(q_out+k_out+v_out, hidden)` matrix; Tinker trained three
    LoRAs against the split factors. The increment is the three `B @ A` blocks
    concatenated on dim 0, Q then K then V -- the only order whose sizes add up
    to the fused matrix (2048+2048+4096 on the 9B).
    """
    fused = dict(pairs)
    for q_name in [name for name in pairs if name.endswith(".in_proj_q.weight")]:
        if q_name in weight_map:
            continue
        prefix = q_name[: -len("in_proj_q.weight")]
        k_name = prefix + "in_proj_k.weight"
        v_name = prefix + "in_proj_v.weight"
        qkv_name = prefix + "in_proj_qkv.weight"
        if qkv_name not in weight_map:
            continue
        if k_name not in pairs or v_name not in pairs:
            raise MergeError(f"{qkv_name} needs split q/k/v LoRAs, missing one of them")
        fused[qkv_name] = ("stacked", (pairs[q_name], pairs[k_name], pairs[v_name]))
        del fused[q_name], fused[k_name], fused[v_name]
    return fused


def merge(base_dir: Path, adapter_dir: Path, out_dir: Path, *, force: bool = False) -> None:
    """Copy `base_dir` to `out_dir` and add every LoRA pair that maps onto it."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    if out_dir.exists():
        if not force:
            raise SystemExit(f"{out_dir} already exists; pass --force to replace it")
        shutil.rmtree(out_dir)

    config = _adapter_config(adapter_dir)
    alpha = float(config.get("lora_alpha") or 32)
    rank = int(config.get("r") or 32)
    weight_map = _base_weight_map(base_dir)
    pairs = fuse_qkv_pairs(_load_pairs(adapter_dir / "adapter_model.safetensors"), weight_map)
    missing = sorted(name for name in pairs if name not in weight_map)
    if missing:
        preview = ", ".join(missing[:6])
        raise MergeError(
            f"{len(missing)} adapter tensors have no base weight (e.g. {preview}). "
            f"The export's key layout does not match {base_dir}."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"base    {base_dir}")
    print(f"adapter {adapter_dir}")
    print(f"out     {out_dir}")
    print(f"device  {device}  pairs={len(pairs)}  alpha={alpha}  r={rank}")

    by_shard: dict[str, list[str]] = defaultdict(list)
    for name in pairs:
        by_shard[weight_map[name]].append(name)

    out_dir.mkdir(parents=True, exist_ok=False)
    try:
        _copy_sidecar(base_dir, out_dir)
        for shard_name, names in by_shard.items():
            source = base_dir / shard_name
            dest = out_dir / shard_name
            tensors = _load_shard(source, device)
            for name in names:
                delta = _delta_for(pairs[name], device=device, dtype=tensors[name].dtype, alpha=alpha, rank=rank)
                if tensors[name].shape != delta.shape:
                    raise MergeError(
                        f"{name}: base {tuple(tensors[name].shape)} != "
                        f"lora delta {tuple(delta.shape)}"
                    )
                tensors[name] = tensors[name] + delta
            save_file({key: value.contiguous().cpu() for key, value in tensors.items()}, str(dest))
            print(f"  wrote {shard_name} ({len(names)} updated)")
        for shard_name in sorted(set(weight_map.values()) - set(by_shard)):
            shutil.copy2(base_dir / shard_name, out_dir / shard_name)
        print(f"wrote {out_dir}")
    except Exception:
        shutil.rmtree(out_dir, ignore_errors=True)
        raise


def _adapter_config(adapter_dir: Path) -> dict[str, Any]:
    return json.loads((adapter_dir / "adapter_config.json").read_text())


def _load_pairs(path: Path) -> dict[str, tuple[Any, Any]]:
    from safetensors import safe_open

    collected: dict[str, dict[str, Any]] = defaultdict(dict)
    with safe_open(str(path), framework="pt") as handle:
        for key in handle.keys():
            mapped = remap_adapter_key(key)
            if mapped is None:
                continue
            name, side = mapped
            collected[name][side] = handle.get_tensor(key)
    pairs = {}
    for name, sides in collected.items():
        if "A" not in sides or "B" not in sides:
            raise MergeError(f"{name} is missing lora_A or lora_B")
        pairs[name] = (sides["A"], sides["B"])
    if not pairs:
        raise MergeError(f"{path} contains no lora_A/lora_B tensors")
    return pairs


def _base_weight_map(base_dir: Path) -> dict[str, str]:
    index = base_dir / "model.safetensors.index.json"
    if index.exists():
        return dict(json.loads(index.read_text())["weight_map"])
    single = base_dir / "model.safetensors"
    if single.exists():
        from safetensors import safe_open

        with safe_open(str(single), framework="pt") as handle:
            return {key: single.name for key in handle.keys()}
    raise MergeError(f"{base_dir} has no model.safetensors")


def _load_shard(path: Path, device) -> dict[str, Any]:
    from safetensors import safe_open

    tensors = {}
    with safe_open(str(path), framework="pt", device=str(device)) as handle:
        for key in handle.keys():
            tensors[key] = handle.get_tensor(key)
    return tensors


def _copy_sidecar(base_dir: Path, out_dir: Path) -> None:
    for name in (
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "vocab.json",
        "merges.txt",
        "chat_template.jinja",
        "preprocessor_config.json",
        "video_preprocessor_config.json",
        "model.safetensors.index.json",
    ):
        source = base_dir / name
        if source.exists():
            shutil.copy2(source, out_dir / name)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--base-model", default=None)
    parser.add_argument("--out", default=None, help="defaults to <checkpoint>/merged")
    parser.add_argument("--force", action="store_true", help="replace an existing merged tree")
    args = parser.parse_args()

    try:
        bundle = resolve_local_checkpoint(args.checkpoint, base_model=args.base_model)
    except CheckpointError as exc:
        print(f"refused: {exc}")
        return 2
    if bundle.policy_adapter is None:
        print(f"refused: {bundle.checkpoint_dir} has no policy adapter to merge")
        return 2
    if bundle.merged_model is not None and args.out is None and not args.force:
        print(f"already merged at {bundle.merged_model}")
        return 0

    base = Path(bundle.base_model)
    if not (base / "config.json").exists():
        print(f"refused: base model {base} is not a local HF directory")
        return 2
    out = Path(args.out) if args.out else bundle.checkpoint_dir / "merged"
    try:
        merge(base, bundle.policy_adapter, out, force=args.force)
    except MergeError as exc:
        print(f"refused: {exc}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Cold-start SFT over Tinker, for either side of the duet.

    python -m duet.train.sft --data runs/coldstart_full/sft_candidates.jsonl

Section 3.3 asks for two cold starts: the editor imitates a teacher's patches,
the policy imitates successful trajectories. Both are the same operation -- fit
LoRA weights to the last assistant message of a rendered conversation -- so they
share this module and differ only in the file they read.

The data format is one JSON object per line with `messages` (the prompt the
model saw) and `response` (the completion to imitate). `probe.py` already writes
its cold-start demonstrations that way.

What this does *not* do is decide whether the result is any good. That is
`probe.py`'s job for the editor and `run_eval.py`'s for the policy, both of
which measure the trained checkpoint the same way they measure anything else.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import random
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

from duet.config import EDITOR_MODEL, RUNS_ROOT, claim_output_dir, load_dotenv

Message = dict[str, Any]


@dataclass
class Example:
    """One demonstration: the conversation, and the reply to be imitated."""

    messages: list[Message]
    response: str
    meta: dict[str, Any] = field(default_factory=dict)

    def conversation(self) -> list[Message]:
        return [*self.messages, {"role": "assistant", "content": self.response}]


def strip_opening_think(response: str) -> str:
    """Drop a leading `<think>` so the target matches what the template prefills.

    A thinking renderer opens the block itself, so a demonstration that opens
    its own trains the model to nest one inside the other. The teacher reaches
    us through a plain chat endpoint with no prefill and writes the tag, so this
    is where the two conventions are reconciled.
    """
    text = (response or "").lstrip()
    if not text.lower().startswith("<think>"):
        return response
    return text[len("<think>") :].lstrip("\n")


def close_think_block(response: str) -> str:
    """Supply the closing tag a teacher omitted before its patch.

    Asking for the tag is not enough to get it. A teacher told to reason in four
    bullets writes four bullets and goes straight to `<patch>`, having taken the
    fourth bullet for the end of the thought, and no amount of restating the
    skeleton reliably changes that. The reply is still a good demonstration --
    the reasoning is there and the patch is there -- so the fix belongs here
    rather than in another round of prompt wording.

    It matters because the tag is the only boundary between the two halves. A
    target without it teaches the editor to run reasoning and patch together,
    and at sampling time the renderer then reads the entire reply as thinking.
    """
    text = response or ""
    if "</think>" in text.lower():
        return text
    match = re.search(r"<patch>", text, re.IGNORECASE)
    if match is None or not text[: match.start()].strip():
        # No patch to separate, or nothing before it: a policy trajectory rather
        # than an editor demonstration, and it has no thinking block to close.
        return text
    return f"{text[: match.start()].rstrip()}\n</think>\n{text[match.start() :]}"


@dataclass
class SFTConfig:
    base_model: str = EDITOR_MODEL.base_model
    #: Defaults to the editor's renderer, since editor cold start is what this
    #: runs first. Policy cold start must pass the policy's renderer explicitly:
    #: whichever is used here has to be the one used at sampling time.
    renderer_name: str = EDITOR_MODEL.renderer_name
    lora_rank: int = 32
    learning_rate: float = 1e-4
    batch_size: int = 4
    epochs: int = 2
    #: Demonstrations longer than this are dropped rather than truncated: a
    #: truncated patch teaches the model to emit one, and an evidence packet
    #: prompt is long enough that a silent right-truncation would cut the
    #: response rather than the history.
    max_length: int = 32_768
    seed: int = 0
    #: Held out from training to give the loss a second reading. Small runs can
    #: set it to 0, in which case only the training loss is reported.
    eval_fraction: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_examples(path: Path) -> list[Example]:
    """Read demonstrations, keeping any extra fields as metadata."""
    examples: list[Example] = []
    for line_number, raw in enumerate(path.read_text().splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        payload = json.loads(line)
        messages = payload.get("messages")
        response = payload.get("response")
        if not messages or not isinstance(response, str) or not response.strip():
            raise ValueError(f"{path}:{line_number} has no usable messages/response pair")
        examples.append(
            Example(
                messages=list(messages),
                response=response,
                meta={k: v for k, v in payload.items() if k not in {"messages", "response"}},
            )
        )
    return examples


def build_data(examples: Sequence[Example], renderer: Any, config: SFTConfig) -> tuple[list[Any], int]:
    """Render demonstrations into training data, returning (data, dropped).

    Weights are normalised per example (`reduction="mean"`), so a long patch and
    a short one contribute equally to the gradient. Without it the loss would be
    dominated by whichever demonstrations happened to be verbose.

    Targets are normalised to the `prefill_think_patch` convention: the opening
    tag the template supplies is removed, and the closing tag the teacher tends
    to omit is restored. Trajectories for the policy carry no thinking block, so
    both steps are no-ops for them.
    """
    from tinker_cookbook.renderers import TrainOnWhat
    from tinker_cookbook.supervised.common import datum_from_model_input_weights

    data: list[Any] = []
    dropped = 0
    for example in examples:
        conversation = example.conversation()
        conversation[-1] = {
            **conversation[-1],
            "content": close_think_block(
                strip_opening_think(str(conversation[-1].get("content") or ""))
            ),
        }
        model_input, weights = renderer.build_supervised_example(
            conversation, train_on_what=TrainOnWhat.LAST_ASSISTANT_MESSAGE
        )
        if model_input.length > config.max_length:
            dropped += 1
            continue
        if float(weights.sum()) <= 0:
            # Nothing to learn from: the renderer found no assistant tokens to
            # train on, which means the demonstration is malformed.
            dropped += 1
            continue
        data.append(
            datum_from_model_input_weights(model_input, weights, max_length=config.max_length, reduction="mean")
        )
    return data, dropped


def _mean_nll(fwd_bwd_result: Any, batch: Sequence[Any]) -> float:
    from tinker_cookbook.supervised.common import compute_mean_nll

    logprobs = [output["logprobs"] for output in fwd_bwd_result.loss_fn_outputs]
    weights = [datum.loss_fn_inputs["weights"] for datum in batch]
    return float(compute_mean_nll(logprobs, weights))


async def fit_lora(
    config: SFTConfig,
    data: Sequence[Any],
    out_dir: Path,
    *,
    n_examples: int,
    dropped: int,
) -> dict[str, Any]:
    """Fit LoRA to already-rendered Tinker datums and checkpoint under `out_dir`.

    Editor cold-start and agent-trajectory SFT share this loop; they differ only
    in how they build `data`.
    """
    load_dotenv()
    if not os.environ.get("TINKER_API_KEY"):
        raise SystemExit("TINKER_API_KEY is not set. Export it, or add it to .env at the repo root.")
    if not data:
        raise SystemExit(f"no usable demonstrations in {n_examples} examples")
    lock = claim_output_dir(out_dir)  # noqa: F841 - the lock lives as long as this handle

    import tinker

    service = tinker.ServiceClient()
    rng = random.Random(config.seed)
    order = list(range(len(data)))
    rng.shuffle(order)
    held_out = int(len(order) * config.eval_fraction)
    eval_data = [data[i] for i in order[:held_out]]
    train_data = [data[i] for i in order[held_out:]]

    training = await service.create_lora_training_client_async(
        base_model=config.base_model, rank=config.lora_rank
    )
    adam = tinker.AdamParams(learning_rate=config.learning_rate)

    stamp = time.strftime("%Y%m%d-%H%M%S")
    started = time.perf_counter()
    steps: list[dict[str, Any]] = []
    epochs: list[dict[str, Any]] = []

    async def read_held_out() -> float | None:
        if not eval_data:
            return None
        forward = await training.forward_async(eval_data, loss_fn="cross_entropy")
        return _mean_nll(await forward.result_async(), eval_data)

    def write_report(model_path: str | None, state_path: str | None = None) -> dict[str, Any]:
        """Persist what is known so far. Called once an epoch, not once a run.

        A checkpoint whose path is only reported at the end is not a fallback:
        the weights survive an interrupted run and the address does not, which
        is exactly what happened to the first attempt at this corpus. Written
        here, an epoch's result is recoverable the moment it exists.
        """
        report = {
            "model_path": model_path,
            "state_path": state_path,
            "config": config.to_dict(),
            "data": {
                "examples": n_examples,
                "usable": len(data),
                "dropped": dropped,
                "train": len(train_data),
                "held_out": len(eval_data),
            },
            "steps": steps,
            "epochs": epochs,
            "final_train_nll": steps[-1]["train_nll"] if steps else None,
            "held_out_nll": epochs[-1]["held_out_nll"] if epochs else None,
            "wall_seconds": round(time.perf_counter() - started, 1),
        }
        (out_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
        return report

    for epoch in range(config.epochs):
        rng.shuffle(train_data)
        first_step = len(steps)
        for start in range(0, len(train_data), config.batch_size):
            batch = train_data[start : start + config.batch_size]
            fwd_bwd = await training.forward_backward_async(batch, loss_fn="cross_entropy")
            optim = await training.optim_step_async(adam)
            fwd_bwd_result = await fwd_bwd.result_async()
            await optim.result_async()

            nll = _mean_nll(fwd_bwd_result, batch)
            steps.append(
                {
                    "epoch": epoch,
                    "step": len(steps),
                    "examples": len(batch),
                    "train_nll": round(nll, 4),
                    "train_ppl": round(math.exp(min(nll, 20.0)), 2),
                }
            )
            print(
                f"  epoch {epoch} step {len(steps) - 1:3d}  "
                f"nll={nll:.4f}  ppl={math.exp(min(nll, 20.0)):.2f}  "
                f"[{time.perf_counter() - started:.0f}s]"
            )

        # Read and saved once an epoch rather than once a run. The 133
        # demonstration cold start ended at 0.17 train against 0.35 held out, a
        # gap wide enough to act on and invisible until it was over -- and with
        # only the last epoch's weights kept, acting on it meant training again.
        # The training loss here is the epoch's mean, because the last batch of
        # an epoch is one draw and swings by more than the gap being watched.
        epoch_steps = steps[first_step:]
        train_nll = sum(s["train_nll"] for s in epoch_steps) / len(epoch_steps)
        eval_nll = await read_held_out()
        # Two checkpoints per epoch, because they are not interchangeable. A
        # sampler checkpoint is refused by `load_state`, so an epoch saved only
        # that way can be measured but never trained on further -- and RL has
        # to resume from exactly where cold start stopped.
        saved = await (
            await training.save_weights_for_sampler_async(name=f"sft-{stamp}-e{epoch}")
        ).result_async()
        state = await (await training.save_state_async(name=f"sft-{stamp}-e{epoch}")).result_async()
        epochs.append(
            {
                "epoch": epoch,
                "train_nll": round(train_nll, 4),
                "held_out_nll": round(eval_nll, 4) if eval_nll is not None else None,
                "model_path": str(saved.path),
                "state_path": str(state.path),
            }
        )
        held_out = f"  held-out nll={eval_nll:.4f}" if eval_nll is not None else ""
        print(f"  epoch {epoch} done  mean train nll={train_nll:.4f}{held_out}")
        print(f"  saved {saved.path}")
        print(f"  state {state.path}\n", flush=True)
        write_report(str(saved.path), str(state.path))

    if epochs:
        model_path = epochs[-1]["model_path"]
        state_path = epochs[-1]["state_path"]
    else:
        saved = await (
            await training.save_weights_for_sampler_async(name=f"sft-{stamp}")
        ).result_async()
        state = await (await training.save_state_async(name=f"sft-{stamp}")).result_async()
        model_path = str(saved.path)
        state_path = str(state.path)
    return write_report(model_path, state_path)


async def run_sft(config: SFTConfig, examples: Sequence[Example], out_dir: Path) -> dict[str, Any]:
    """Fit LoRA weights to `examples` and save a checkpoint under `out_dir`.

    Returns the report, including the `model_path` that a sampling client needs
    to load the result in another process.
    """
    from tinker_cookbook import renderers, tokenizer_utils

    tokenizer = tokenizer_utils.get_tokenizer(config.base_model)
    renderer = renderers.get_renderer(config.renderer_name, tokenizer, model_name=config.base_model)
    data, dropped = build_data(examples, renderer, config)
    return await fit_lora(
        config, data, out_dir, n_examples=len(examples), dropped=dropped
    )


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="jsonl with `messages` and `response`")
    parser.add_argument("--base-model", default=EDITOR_MODEL.base_model)
    parser.add_argument("--renderer", default=EDITOR_MODEL.renderer_name)
    parser.add_argument("--lora-rank", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--max-length", type=int, default=32_768)
    parser.add_argument("--eval-fraction", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    config = SFTConfig(
        base_model=args.base_model,
        renderer_name=args.renderer,
        lora_rank=args.lora_rank,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        epochs=args.epochs,
        max_length=args.max_length,
        eval_fraction=args.eval_fraction,
        seed=args.seed,
    )
    examples = load_examples(Path(args.data))
    out_dir = Path(args.out) if args.out else RUNS_ROOT / f"sft-{time.strftime('%Y%m%d-%H%M%S')}"

    print(f"sft: {len(examples)} demonstrations from {args.data}")
    print(f"  {config.base_model} lora rank {config.lora_rank}, lr {config.learning_rate}")
    print(f"  {config.epochs} epochs at batch size {config.batch_size}\n")

    report = await run_sft(config, examples, out_dir)

    print(f"\n  usable {report['data']['usable']}/{report['data']['examples']}", end="")
    if report["data"]["dropped"]:
        print(f" ({report['data']['dropped']} dropped as too long or unlearnable)", end="")
    print()
    # One line per epoch with its own checkpoint, because which epoch to sample
    # from is a decision, and it is made by reading the two losses against each
    # other rather than by taking the last one.
    for row in report["epochs"]:
        held_out = "-" if row["held_out_nll"] is None else f"{row['held_out_nll']:.4f}"
        print(f"  epoch {row['epoch']}  train {row['train_nll']:.4f}  held out {held_out}")
        print(f"           {row['model_path']}")
        print(f"           {row['state_path']}")
    print(f"\nmodel_path: {report['model_path']}")
    print(f"state_path: {report['state_path']}")
    print(f"wrote {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))

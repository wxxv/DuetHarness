"""Tinker LoRA SFT on Harness-R1-style successful tool-call trajectories.

    python -m duet.train.agent_sft --data path/to/success_taskdedup.jsonl --dry-render
    python -m duet.train.agent_sft --data path/to/success_taskdedup.jsonl --out runs/agent_sft_alfworld

Paper Agent SFT is full-parameter LlamaFactory on the target's own no-harness
successes. This module keeps that *data and loss* protocol and swaps the
optimiser for Tinker LoRA:

- one complete multi-turn episode per row, success-only and already task-deduped
- loss on every assistant turn (`ALL_ASSISTANT_MESSAGES`), not just the last
- `qwen3_5_disable_thinking`, cutoff 24576, 2 epochs
- OpenAI `tool_calls` converted to Tinker `ToolCall`s, and the Qwen3.5 `<tools>`
  preamble injected so training matches vLLM `enable_thinking=false` inference

It does *not* change the actor identity of the data. Flash teacher rollouts stay
distillation; a 9B self-rollout file is what the paper trained on.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from pathlib import Path
from typing import Any, Sequence

from duet.config import POLICY_MODEL, RUNS_ROOT, TINKER_PRICE_TRAIN_PER_MTOK, load_dotenv
from duet.train.sft import SFTConfig, fit_lora

Message = dict[str, Any]

ALFWORLD_TOOLS: list[dict[str, Any]] = [
    {
        "name": "take_action",
        "description": "Take an action.",
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "description": "The action you would like to take",
                }
            },
            "required": ["action"],
            "additionalProperties": False,
        },
    }
]

WEBSHOP_TOOLS: list[dict[str, Any]] = [
    {
        "name": "search_action",
        "description": "Use search functionality with specified keywords.",
        "parameters": {
            "type": "object",
            "properties": {
                "keywords": {
                    "type": "string",
                    "description": "The keywords to use in the search function.",
                }
            },
            "required": ["keywords"],
            "additionalProperties": False,
        },
    },
    {
        "name": "click_action",
        "description": "Click a button or link with a specified value.",
        "parameters": {
            "type": "object",
            "properties": {
                "value": {
                    "type": "string",
                    "description": "The value to click from the list of available actions.",
                }
            },
            "required": ["value"],
            "additionalProperties": False,
        },
    },
]

DBBENCH_TOOLS: list[dict[str, Any]] = [
    {
        "name": "execute_sql",
        "description": "Executes a given SQL statement on the database and returns the result.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The SQL query to be executed.",
                }
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "commit_final_answer",
        "description": "Commits the final answer after all operations are completed.",
        "parameters": {
            "type": "object",
            "properties": {
                "answers": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "The list of final answers to commit.",
                }
            },
            "required": ["answers"],
            "additionalProperties": False,
        },
    },
]

BENCHMARK_TOOLS = {
    "alfworld": ALFWORLD_TOOLS,
    "webshop": WEBSHOP_TOOLS,
    "dbbench": DBBENCH_TOOLS,
}

KEEP_KEYS = {"role", "content", "name", "tool_call_id", "tool_calls"}


def _tool_name(tool_call: Any) -> str | None:
    if isinstance(tool_call, dict):
        function = tool_call.get("function") or {}
        if isinstance(function, dict):
            name = function.get("name")
            return str(name) if name else None
        return None
    function = getattr(tool_call, "function", None)
    name = getattr(function, "name", None)
    return str(name) if name else None


def tool_names_in(messages: Sequence[Message]) -> set[str]:
    names: set[str] = set()
    for message in messages:
        for tool_call in message.get("tool_calls") or []:
            name = _tool_name(tool_call)
            if name:
                names.add(name)
    return names


def infer_benchmark(messages: Sequence[Message], metadata: dict[str, Any] | None = None) -> str | None:
    raw = str((metadata or {}).get("benchmark") or "").lower()
    if raw in BENCHMARK_TOOLS:
        return raw
    names = tool_names_in(messages)
    if names == {"take_action"}:
        return "alfworld"
    if names <= {"search_action", "click_action"} and names:
        return "webshop"
    if names <= {"execute_sql", "commit_final_answer"} and names:
        return "dbbench"
    return None


def tools_for(messages: Sequence[Message], metadata: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    benchmark = infer_benchmark(messages, metadata)
    if benchmark is None:
        return []
    return BENCHMARK_TOOLS[benchmark]


def to_tool_call(raw: Any) -> Any:
    """Turn a stored OpenAI tool_call dict into a Tinker `ToolCall`."""
    from tinker_cookbook.renderers.base import ToolCall

    if isinstance(raw, ToolCall):
        return raw
    if not isinstance(raw, dict):
        raise TypeError(f"unsupported tool_call type: {type(raw)!r}")
    function = raw.get("function") or {}
    name = function.get("name")
    if not name:
        raise ValueError(f"tool_call missing function.name: {raw!r}")
    arguments = function.get("arguments")
    if arguments is None:
        arguments = "{}"
    if not isinstance(arguments, str):
        arguments = json.dumps(arguments, ensure_ascii=False)
    return ToolCall(
        id=raw.get("id"),
        function=ToolCall.FunctionBody(name=str(name), arguments=arguments),
    )


def convert_openai_messages(messages: Sequence[Message]) -> list[Message]:
    """Keep the OpenAI chat fields Tinker can render, and wrap tool_calls."""
    converted: list[Message] = []
    for message in messages:
        if not isinstance(message, dict) or message.get("role") not in {
            "system",
            "user",
            "assistant",
            "tool",
        }:
            continue
        out = {key: message[key] for key in KEEP_KEYS if key in message and message[key] is not None}
        if out.get("role") == "assistant" and "content" not in out:
            out["content"] = ""
        if out.get("tool_calls"):
            out["tool_calls"] = [to_tool_call(item) for item in out["tool_calls"]]
        converted.append(out)
    return converted


def already_has_tools_preamble(messages: Sequence[Message]) -> bool:
    for message in messages:
        if message.get("role") != "system":
            continue
        if "<tools>" in str(message.get("content") or ""):
            return True
    return False


def inject_tools(
    messages: Sequence[Message],
    tools: Sequence[dict[str, Any]],
    renderer: Any,
) -> list[Message]:
    """Put the Qwen3.5 tools block in front of the stored system prompt.

    vLLM does this from the `tools` request field at inference time. The stored
    `openai_messages` only have the prose system prompt, so SFT has to add the
    same block or the trained policy never sees the schema it will be asked to
    call.
    """
    if not tools or already_has_tools_preamble(messages):
        return list(messages)
    system = next((message for message in messages if message.get("role") == "system"), None)
    prefix = renderer.create_conversation_prefix_with_tools(
        list(tools),
        system_prompt=str((system or {}).get("content") or ""),
    )
    rest = [message for message in messages if message.get("role") != "system"]
    return list(prefix) + rest


def load_trajectories(paths: Sequence[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in paths:
        for line_number, raw in enumerate(path.read_text().splitlines(), start=1):
            line = raw.strip()
            if not line:
                continue
            payload = json.loads(line)
            messages = payload.get("messages")
            if not isinstance(messages, list) or not messages:
                raise ValueError(f"{path}:{line_number} has no messages")
            metadata = payload.get("metadata") or {}
            if not isinstance(metadata, dict):
                metadata = {}
            rows.append({"messages": messages, "metadata": metadata, "source": str(path)})
    return rows


def prepare_conversation(
    row: dict[str, Any],
    renderer: Any,
    *,
    inject: bool,
) -> list[Message]:
    messages = convert_openai_messages(row["messages"])
    if inject:
        messages = inject_tools(messages, tools_for(messages, row.get("metadata")), renderer)
    return messages


def build_agent_data(
    rows: Sequence[dict[str, Any]],
    renderer: Any,
    config: SFTConfig,
    *,
    inject: bool = True,
) -> tuple[list[Any], dict[str, Any]]:
    """Render each episode as one supervised example, loss on every assistant turn.

    One sequence per trajectory, matching LlamaFactory full-conversation SFT.
    Prefix-expanded per-turn examples would match Tinker's generation prompt
    more tightly and cost several times more; that is not the paper protocol.
    """
    import logging

    from tinker_cookbook.renderers import TrainOnWhat
    from tinker_cookbook.supervised.common import datum_from_model_input_weights

    # One sequence per episode is the paper protocol. The renderer warns because
    # it strips thinking from history; with thinking already off the trained
    # tokens are still the tool calls.
    logging.getLogger("tinker_cookbook.renderers.base").setLevel(logging.ERROR)

    data: list[Any] = []
    lengths: list[int] = []
    dropped_long = 0
    dropped_empty = 0
    assistant_turns = 0
    for row in rows:
        conversation = prepare_conversation(row, renderer, inject=inject)
        if not any(message.get("role") == "assistant" for message in conversation):
            dropped_empty += 1
            continue
        assistant_turns += sum(1 for message in conversation if message.get("role") == "assistant")
        model_input, weights = renderer.build_supervised_example(
            conversation, train_on_what=TrainOnWhat.ALL_ASSISTANT_MESSAGES
        )
        length = model_input.length
        if length > config.max_length:
            dropped_long += 1
            continue
        if float(weights.sum()) <= 0:
            dropped_empty += 1
            continue
        lengths.append(length)
        data.append(
            datum_from_model_input_weights(
                model_input, weights, max_length=config.max_length, reduction="mean"
            )
        )
    stats = {
        "source_rows": len(rows),
        "usable": len(data),
        "dropped_long": dropped_long,
        "dropped_empty": dropped_empty,
        "assistant_turns": assistant_turns,
        "tokens": {
            "n": len(lengths),
            "sum": int(sum(lengths)),
            "mean": round(statistics.fmean(lengths), 1) if lengths else 0.0,
            "median": int(statistics.median(lengths)) if lengths else 0,
            "p90": int(sorted(lengths)[int(0.9 * (len(lengths) - 1))]) if lengths else 0,
            "max": max(lengths) if lengths else 0,
        },
        "estimated_train_tokens": int(sum(lengths)) * config.epochs,
        "estimated_train_usd": round(
            (sum(lengths) * config.epochs / 1_000_000) * TINKER_PRICE_TRAIN_PER_MTOK, 2
        ),
    }
    return data, stats


def load_tokenizer(base_model: str) -> Any:
    from tinker_cookbook import tokenizer_utils

    candidates = [base_model]
    extra = os.environ.get("DUET_TOKENIZER_PATH")
    if extra:
        candidates.insert(0, extra)
    last: Exception | None = None
    for name in candidates:
        try:
            return tokenizer_utils.get_tokenizer(name)
        except Exception as exc:  # noqa: BLE001 - try the next candidate
            last = exc
    raise SystemExit(f"could not load tokenizer for {base_model}: {last}")


def load_renderer(config: SFTConfig) -> Any:
    from tinker_cookbook import renderers

    tokenizer = load_tokenizer(config.base_model)
    return renderers.get_renderer(config.renderer_name, tokenizer, model_name=config.base_model)


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        action="append",
        required=True,
        help="success_taskdedup.jsonl; pass repeatedly to mix benchmarks",
    )
    parser.add_argument("--base-model", default=POLICY_MODEL.base_model)
    parser.add_argument("--renderer", default=POLICY_MODEL.renderer_name)
    parser.add_argument("--lora-rank", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--max-length", type=int, default=24_576)
    parser.add_argument("--eval-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default=None)
    parser.add_argument(
        "--no-inject-tools",
        action="store_true",
        help="leave the stored system prompt untouched (train/serve mismatch)",
    )
    parser.add_argument(
        "--dry-render",
        action="store_true",
        help="render locally, print length/cost stats, and do not call Tinker",
    )
    args = parser.parse_args()

    load_dotenv()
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
    paths = [Path(item) for item in args.data]
    rows = load_trajectories(paths)
    renderer = load_renderer(config)
    data, stats = build_agent_data(rows, renderer, config, inject=not args.no_inject_tools)

    print(f"agent-sft: {stats['source_rows']} trajectories from {len(paths)} file(s)")
    print(f"  {config.base_model}  renderer {config.renderer_name}  lora {config.lora_rank}")
    print(f"  {config.epochs} epochs  batch {config.batch_size}  lr {config.learning_rate}  cutoff {config.max_length}")
    print(
        f"  usable {stats['usable']}  dropped_long {stats['dropped_long']}  "
        f"dropped_empty {stats['dropped_empty']}"
    )
    tokens = stats["tokens"]
    print(
        f"  tokens mean {tokens['mean']}  median {tokens['median']}  "
        f"p90 {tokens['p90']}  max {tokens['max']}  sum {tokens['sum']}"
    )
    print(
        f"  estimated train tokens {stats['estimated_train_tokens']}  "
        f"~${stats['estimated_train_usd']} at ${TINKER_PRICE_TRAIN_PER_MTOK}/M"
    )

    if args.dry_render:
        return 0
    if not data:
        raise SystemExit("no usable trajectories after rendering")

    out_dir = Path(args.out) if args.out else RUNS_ROOT / f"agent-sft-{time.strftime('%Y%m%d-%H%M%S')}"
    print(f"\n  writing {out_dir}\n")
    report = await fit_lora(
        config, data, out_dir, n_examples=stats["source_rows"], dropped=stats["dropped_long"] + stats["dropped_empty"]
    )
    (out_dir / "render_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False))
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
    import asyncio

    raise SystemExit(asyncio.run(main()))

"""The offline eval path: resolve an exported checkpoint, talk to a fake server.

Nothing here starts vLLM or WebShop. A wrong adapter path or a think-block that
leaks into the action would only show up after a 9B is already on the GPU, which
is the expensive way to find a layout bug.
"""

from __future__ import annotations

import json
from pathlib import Path
import httpx
import pytest

from duet.eval.local_checkpoint import (
    CHECKPOINTS_ROOT,
    CheckpointError,
    relocate,
    resolve_checkpoint_dir,
    resolve_local_checkpoint,
)
from duet.eval.run_local import load_bundle_harness
from duet.harness.h0 import initial_harness
from duet.rollout.openai_sampler import (
    DEFAULT_EXTRA_BODY,
    OpenAICompatSampler,
    discover_model,
    visible_action,
)
from duet.scripts.merge_local_policy import fuse_qkv_pairs, lora_delta, remap_adapter_key
from duet.scripts.serve_local_policy import vllm_argv


def a_hf_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text("{}")
    (path / "tokenizer.json").write_text("{}")
    (path / "model.safetensors.index.json").write_text("{}")
    return path


def an_adapter(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / "adapter_config.json").write_text("{}")
    (path / "adapter_model.safetensors").write_text("")
    return path


def a_c18(root: Path, *, fingerprint: str | None = None) -> Path:
    """A loop-style export: run/C18_r08 plus BEST, with a real harness file."""
    spec = initial_harness()
    run = root / "duet_main"
    cache = run / "_cache" / "policy" / "phase-p-m15"
    adapter = an_adapter(cache / "peft_adapter")
    checkpoint = run / "C18_r08"
    checkpoint.mkdir(parents=True)
    (checkpoint / "harness.json").write_text(spec.to_json())
    (checkpoint / "peft_adapter").symlink_to(adapter)
    (checkpoint / "meta.json").write_text(
        json.dumps(
            {
                "n": 18,
                "tag": "C18_r08",
                "harness_path": "runs/duet_main/round-08/phase_e/harness.json",
                "harness_fingerprint": fingerprint or spec.fingerprint(),
                "policy": {"ok": True, "cache": str(cache)},
            }
        )
    )
    (run / "BEST").symlink_to("C18_r08")
    (run / "export.json").write_text(
        json.dumps(
            {
                "run": "duet_main",
                "base_model": "/abs/old/tree/checkpoints/Qwen3.5-9B",
                "checkpoints": [{"n": 18}],
            }
        )
    )
    return checkpoint


def a_c00(root: Path) -> Path:
    spec = initial_harness()
    run = root / "duet_main"
    checkpoint = run / "C00_init"
    checkpoint.mkdir(parents=True)
    (checkpoint / "meta.json").write_text(
        json.dumps(
            {
                "n": 0,
                "tag": "C00_init",
                "harness_path": "h0",
                "harness_local": None,
                "harness_fingerprint": spec.fingerprint(),
                "policy": None,
            }
        )
    )
    (run / "export.json").write_text(
        json.dumps({"base_model": str(a_hf_dir(root / "Qwen3.5-9B"))})
    )
    return checkpoint


# -- resolving exports --------------------------------------------------------


def test_a_run_root_follows_best(tmp_path):
    checkpoint = a_c18(tmp_path)
    a_hf_dir(tmp_path / "Qwen3.5-9B")
    bundle = resolve_local_checkpoint(checkpoint.parent)
    assert bundle.tag == "C18_r08"
    assert bundle.n == 18
    assert bundle.policy_adapter is not None
    assert bundle.policy_adapter.name == "peft_adapter"
    assert Path(bundle.harness_source).name == "harness.json"


def test_c00_is_the_base_policy_on_h0(tmp_path):
    checkpoint = a_c00(tmp_path)
    bundle = resolve_local_checkpoint(checkpoint)
    assert bundle.policy_adapter is None
    assert bundle.harness_source == "h0"
    spec = load_bundle_harness(bundle, "webshop")
    assert spec.fingerprint() == initial_harness().fingerprint()


def test_a_recorded_checkpoints_prefix_is_rewritten_onto_this_repo(tmp_path, monkeypatch):
    local = a_hf_dir(tmp_path / "checkpoints" / "unique-base-xyz")
    monkeypatch.setattr("duet.eval.local_checkpoint.REPO_ROOT", tmp_path)
    monkeypatch.setattr(
        "duet.eval.local_checkpoint.CHECKPOINTS_ROOT", tmp_path / "checkpoints"
    )
    found = relocate("/abs/old/tree/checkpoints/unique-base-xyz")
    assert found == local.resolve()


def test_an_sft_dump_prefers_the_merged_tree(tmp_path):
    dump = tmp_path / "Qwen3.5-9B-agent-sft-webshop"
    merged = a_hf_dir(dump / "merged")
    adapter = an_adapter(dump / "tinker_adapter")
    (dump / "export.json").write_text(
        json.dumps(
            {
                "adapter_dir": str(adapter),
                "merged_dir": str(merged),
                "base_model": str(a_hf_dir(tmp_path / "Qwen3.5-9B")),
            }
        )
    )
    bundle = resolve_local_checkpoint(dump)
    assert bundle.merged_model == merged.resolve()
    assert bundle.harness_source == "h0"
    assert bundle.policy_adapter == adapter.resolve()


def test_a_harness_that_no_longer_matches_its_export_is_refused(tmp_path):
    checkpoint = a_c18(tmp_path, fingerprint="not-the-real-hash")
    bundle = resolve_local_checkpoint(checkpoint)
    with pytest.raises(CheckpointError, match="hashes to"):
        load_bundle_harness(bundle, "webshop")


def test_a_missing_name_is_refused():
    with pytest.raises(CheckpointError, match="not a checkpoint"):
        resolve_checkpoint_dir("definitely-not-a-checkpoint")


def test_a_run_export_without_a_specific_c_is_refused(tmp_path):
    run = tmp_path / "duet_main"
    run.mkdir()
    (run / "export.json").write_text(json.dumps({"run": "duet_main", "checkpoints": []}))
    with pytest.raises(CheckpointError, match="BEST"):
        resolve_local_checkpoint(run)


# -- merging ------------------------------------------------------------------


def test_exported_adapter_keys_map_onto_the_hf_weight_names():
    """The Tinker export prefixes every tensor with `base_model.model.`."""
    assert remap_adapter_key(
        "base_model.model.lm_head.lora_A.weight"
    ) == ("lm_head.weight", "A")
    assert remap_adapter_key(
        "base_model.model.model.language_model.layers.0.linear_attn.in_proj_q.lora_B.weight"
    ) == ("model.language_model.layers.0.linear_attn.in_proj_q.weight", "B")
    assert remap_adapter_key(
        "base_model.model.model.layers.3.self_attn.q_proj.lora_A.default.weight"
    ) == ("model.layers.3.self_attn.q_proj.weight", "A")


def test_split_qkv_loras_stack_onto_the_fused_base_weight():
    torch = pytest.importorskip("torch")
    pairs = {
        "model.language_model.layers.0.linear_attn.in_proj_q.weight": (
            torch.ones(2, 4),
            torch.ones(1, 2),
        ),
        "model.language_model.layers.0.linear_attn.in_proj_k.weight": (
            torch.ones(2, 4),
            torch.ones(1, 2),
        ),
        "model.language_model.layers.0.linear_attn.in_proj_v.weight": (
            torch.ones(2, 4),
            torch.ones(2, 2),
        ),
    }
    weight_map = {"model.language_model.layers.0.linear_attn.in_proj_qkv.weight": "shard"}
    fused = fuse_qkv_pairs(pairs, weight_map)
    assert "in_proj_qkv.weight" in list(fused)[0]
    kind, stacked = fused["model.language_model.layers.0.linear_attn.in_proj_qkv.weight"]
    assert kind == "stacked" and len(stacked) == 3


def test_the_lora_delta_is_b_times_a_scaled_by_alpha_over_r():
    torch = pytest.importorskip("torch")
    matrix_a = torch.ones(2, 4)
    matrix_b = torch.ones(3, 2)
    delta = lora_delta(matrix_a, matrix_b, alpha=32, rank=32)
    assert tuple(delta.shape) == (3, 4)
    assert torch.equal(delta, torch.full((3, 4), 2.0))


# -- serving ------------------------------------------------------------------


def test_vllm_serves_lora_when_there_is_no_merged_tree(tmp_path):
    a_hf_dir(tmp_path / "Qwen3.5-9B")
    checkpoint = a_c18(tmp_path)
    bundle = resolve_local_checkpoint(checkpoint, base_model=str(tmp_path / "Qwen3.5-9B"))
    argv = vllm_argv(
        bundle,
        host="127.0.0.1",
        port=8100,
        max_model_len=32768,
        gpu_memory_utilization=0.9,
        max_num_seqs=8,
        served_model_name="policy",
    )
    assert "--enable-lora" in argv
    assert any(item.startswith("policy=") for item in argv)
    assert str((tmp_path / "Qwen3.5-9B").resolve()) in argv


def test_vllm_does_not_stack_lora_on_a_merged_tree(tmp_path):
    dump = tmp_path / "sft"
    a_hf_dir(dump / "merged")
    an_adapter(dump / "tinker_adapter")
    (dump / "export.json").write_text(
        json.dumps({"merged_dir": str(dump / "merged"), "base_model": str(dump / "merged")})
    )
    bundle = resolve_local_checkpoint(dump)
    argv = vllm_argv(
        bundle,
        host="127.0.0.1",
        port=8100,
        max_model_len=8192,
        gpu_memory_utilization=0.9,
        max_num_seqs=4,
        served_model_name="policy",
    )
    assert "--enable-lora" not in argv
    assert str((dump / "merged").resolve()) in argv


# -- sampling -----------------------------------------------------------------


class FakeVLLM:
    """A `/v1` that records the body it was asked to complete."""

    def __init__(self, content: str = "search[mug]", *, reasoning: str | None = None) -> None:
        self.bodies: list[dict] = []
        self.content = content
        self.reasoning = reasoning

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self._handle)

    def _handle(self, request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "policy"}]})
        payload = json.loads(request.content)
        self.bodies.append(payload)
        message = {"role": "assistant", "content": self.content}
        if self.reasoning is not None:
            message["reasoning_content"] = self.reasoning
        return httpx.Response(
            200,
            json={
                "choices": [{"message": message, "finish_reason": "stop"}],
                "usage": {
                    "prompt_tokens": 12,
                    "completion_tokens": 3,
                    "prompt_tokens_details": None,
                },
            },
        )


def test_the_request_disables_thinking():
    """Without this, Qwen3.5 spends the 256-token action budget on a think block."""
    assert DEFAULT_EXTRA_BODY["enable_thinking"] is False
    assert DEFAULT_EXTRA_BODY["chat_template_kwargs"]["enable_thinking"] is False
    # Same as tinker.SamplingParams defaults used by the official val.
    assert DEFAULT_EXTRA_BODY["top_p"] == 1.0
    assert DEFAULT_EXTRA_BODY["top_k"] == -1
    assert DEFAULT_EXTRA_BODY["stop"] == ["<|im_end|>"]


def test_a_think_block_is_stripped_from_the_action():
    assert visible_action("<think>\nplan\n</think>\n\nsearch[mug]") == "search[mug]"
    assert visible_action("search[mug]") == "search[mug]"


async def test_the_sampler_sends_disable_thinking_and_returns_the_visible_action():
    fake = FakeVLLM(content="<think></think>\nclick[buy now]")
    sampler = OpenAICompatSampler(
        base_url="http://127.0.0.1:8100/v1",
        transport=fake.transport(),
        max_retries=1,
    )
    sampled = await sampler.sample([{"role": "user", "content": "obs"}])
    assert sampled.text == "click[buy now]"
    assert fake.bodies[0]["enable_thinking"] is False
    assert fake.bodies[0]["chat_template_kwargs"]["enable_thinking"] is False
    assert fake.bodies[0]["top_p"] == 1.0
    assert fake.bodies[0]["stop"] == ["<|im_end|>"]
    assert fake.bodies[0]["messages"][0]["content"] == "obs"
    assert sampler.usage()["completion_tokens"] == 3
    assert sampler.usage()["cached_prompt_tokens"] == 0


async def test_reasoning_content_is_not_the_action():
    """The action lives in `content`. Using reasoning_content would submit a plan."""
    fake = FakeVLLM(content="search[mug]", reasoning="I should look at mugs first")
    sampler = OpenAICompatSampler(
        base_url="http://127.0.0.1:8100/v1",
        transport=fake.transport(),
        max_retries=1,
    )
    sampled = await sampler.sample([{"role": "user", "content": "obs"}])
    assert sampled.text == "search[mug]"


async def test_discover_model_reads_the_first_advertised_id():
    fake = FakeVLLM()
    assert await discover_model("http://127.0.0.1:8100/v1", transport=fake.transport()) == "policy"


# -- live export, if the machine has it ---------------------------------------


@pytest.mark.skipif(
    not (CHECKPOINTS_ROOT / "duet_main" / "BEST").exists(),
    reason="no exported duet_main checkpoint on this machine",
)
def test_the_exported_duet_main_best_resolves():
    bundle = resolve_local_checkpoint(CHECKPOINTS_ROOT / "duet_main" / "BEST")
    assert bundle.tag == "C18_r08"
    assert bundle.n == 18
    assert bundle.policy_adapter is not None
    assert (Path(bundle.harness_source)).is_file()
    spec = load_bundle_harness(bundle, "webshop")
    assert spec.fingerprint() == bundle.recorded_fingerprint


@pytest.mark.skipif(
    not (CHECKPOINTS_ROOT / "Qwen3.5-9B" / "config.json").exists(),
    reason="no local Qwen3.5-9B weights",
)
def test_the_local_base_model_is_a_servable_directory():
    bundle = resolve_local_checkpoint(CHECKPOINTS_ROOT / "duet_main" / "BEST")
    assert Path(bundle.base_model).is_dir()
    assert bundle.weights_dir().is_dir()
    assert (bundle.weights_dir() / "config.json").exists()

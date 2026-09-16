# DuetHarness

**Bidirectional Policy–Harness Co-Optimization for LLM Agents**

[Overview](#overview) · [Results](#results) · [Checkpoints](#checkpoints) · [Layout](#repository-layout) · [Installation](#installation) · [Data](#data) · [Training](#training) · [Evaluation](#evaluation) · [Citation](#citation)

An LLM agent's capability is a joint property of its *policy* and its *harness* —
the executable runtime that decides what the model reads, which actions it may
take, and how the episode unfolds. DuetHarness trains both sides: it alternates
reinforcement learning between the policy and a learnable harness editor.

## Overview

<p align="center">
  <img src="assets/duetharness.png" alt="DuetHarness alternating Phase-E / Phase-P">
</p>

<p align="center">
  <img src="assets/algorithm.png" alt="Algorithm 1: DuetHarness training procedure">
</p>

Each round has two phases. **Phase-E** freezes the policy, compresses its
rollouts into an evidence packet, and trains the editor with GRPO. Every
candidate patch is compiled into sandboxed hooks and scored by rerunning an
evidence batch plus a task-disjoint transfer batch. The updated editor then
writes a persistent patch into the harness. **Phase-P** freezes the editor and
trains the policy with GRPO under the new harness mixed with a pool of earlier
ones.

A patch is JSON with up to 8 actions — `add_hook`, `replace_hook`, `delete_hook`,
`set_param` — over five hook points:

| Hook | When it runs | Permitted effects |
| --- | --- | --- |
| `on_episode_start` | once, before the first decision | `inject_guidance` |
| `on_before_decision` | before each model call | `inject_guidance`, `transform_context` |
| `on_before_action` | before environment execution | `normalize_action`, `block_and_reprompt` |
| `on_after_feedback` | after non-terminal feedback | `inject_guidance`, `transform_context` |
| `on_before_commit` | before an irreversible submission | `normalize_action`, `block_and_reprompt` |

WebShop and DBBench expose all five; ALFWorld the first four. Hook bodies are ordinary
Python under a restricted subset — no imports, I/O, reflection, or unbounded
loops. A hook that raises is ignored. Budgets move only through `set_param`.
Hooks see only what the policy sees.

## Results

Held-out test. Policy and editor start from Qwen3.5-9B with independent rank-32
LoRA adapters. Δ is the gain over that method's own vanilla (the default
harness for Harness-R1, h₀ for DuetHarness). †Reflexion is success@2 and is
not ranked. ‡Uses a stronger SFT Qwen3.5-9B policy.

| Method | WebShop Score | WebShop Succ. | ALFWorld unseen | ALFWorld seen | DBBench |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Baselines** | | | | | |
| Qwen3.5-9B + default | 65.8 | 32.0 | 29.9 | 41.4 | 61.7 |
| SFT Qwen3.5-9B | 68.8 | 38.0 | 56.0 | 59.3 | 59.3 |
| **Prompt-based** | | | | | |
| ReAct | 66.8 | 37.4 | 43.3 | 44.3 | 60.0 |
| Self-Refine | 61.7 | 29.0 | 40.3 | 37.9 | 58.3 |
| Reflexion† | 61.2 | 43.6 | 53.0 | 57.9 | 67.7 |
| **Frontier editors** | | | | | |
| Qwen3.5-397B | 66.5 | 37.2 | 31.3 | 42.9 | 60.3 |
| Qwen3.5-397B‡ | 66.3 | 38.6 | 53.7 | 56.4 | 59.3 |
| DeepSeek-V4-Pro | 66.2 | 36.8 | 32.8 | 41.4 | 62.3 |
| DeepSeek-V4-Pro‡ | 67.2 | 38.0 | 58.2 | 57.1 | 63.3 |
| Kimi-K2.6 | 66.0 | 38.2 | 33.6 | 42.1 | 61.7 |
| Kimi-K2.6‡ | 66.7 | 39.8 | 49.3 | 57.9 | 61.3 |
| **Learned editors** | | | | | |
| Harness-R1 | 69.0 | 41.0 | 52.2 | 45.7 | 65.0 |
| Δ | +3.2 | +9.0 | +22.4 | +4.3 | +3.3 |
| Harness-R1‡ | 69.6 | 40.0 | 77.6 | 70.7 | 64.7 |
| Δ‡ | +0.8 | +2.0 | +21.6 | +11.4 | +5.4 |
| **Ours** | | | | | |
| Qwen3.5-9B + h₀ | 47.8 | 22.2 | 41.8 | 47.9 | 59.0 |
| **DuetHarness** | **74.0** | **45.8** | **94.8** | **90.7** | **66.0** |
| Δ | +26.2 | +23.6 | +53.0 | +42.8 | +7 |

From h₀, ten rounds raise WebShop success 22.2 → 45.8 (score 47.8 → 74.0),
ALFWorld 41.8 → 94.8 unseen / 47.9 → 90.7 seen, and DBBench 59.0 → 65.7 on
the official 300-task test. Mean environment steps drop
7.8 → 4.4 on WebShop and 31.7 → 17.4 on ALFWorld; mean prompt tokens drop
20.4k → 6.8k and 210k → 80k. Ablations, per-family ALFWorld numbers, and the
round-by-round hook traces are in the paper.

## Checkpoints

If you want to reproduce our experimental results, download the frozen
(policy, harness) pairs behind the **DuetHarness** row from Hugging Face:
**[Xavi-99/DuetHarness](https://huggingface.co/Xavi-99/DuetHarness)**
(Qwen3.5-9B; private for now). Each folder ships a standalone `merged/`
policy (LoRA already baked in) and a `harness.json`.

| Subfolder | Benchmark | Held-out split |
| --- | --- | --- |
| [webshop](https://huggingface.co/Xavi-99/DuetHarness/tree/main/webshop) | WebShop | `test` (500) |
| [alfworld](https://huggingface.co/Xavi-99/DuetHarness/tree/main/alfworld) | ALFWorld | `test_unseen` (134), `test_seen` (140) |
| [dbbench](https://huggingface.co/Xavi-99/DuetHarness/tree/main/dbbench) | DBBench | `test` (300) |


Prepare the [data](#data), start the matching environment service from
[Training](#training), then score the official test splits (`run_local`
defaults to `--limit 200`; the commands below use the full split).
Reproduction needs a GPU env with vLLM:

```bash
conda create -n duet-vllm -c conda-forge python=3.12
conda activate duet-vllm
pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu126
pip install vllm==0.17.1
pip install -e .

huggingface-cli download Xavi-99/DuetHarness --local-dir checkpoints/DuetHarness

# duet-vllm
python -m duet.scripts.serve_local_policy \
    --checkpoint checkpoints/DuetHarness/webshop \
    --gpu 0 \
    -- --language-model-only

# duet env; WebShop service already up
python -m duet.eval.run_local \
    --checkpoint checkpoints/DuetHarness/webshop \
    --benchmark webshop --split test --limit 500
```

Then serve the ALFWorld checkpoint the same way and, with the ALFWorld
service up:

```bash
python -m duet.eval.run_local \
    --checkpoint checkpoints/DuetHarness/alfworld \
    --benchmark alfworld --split test_unseen --limit 134
python -m duet.eval.run_local \
    --checkpoint checkpoints/DuetHarness/alfworld \
    --benchmark alfworld --split test_seen --limit 140
```

Then serve the DBBench checkpoint the same way and, with the DBBench
service up:

```bash
python -m duet.eval.run_local \
    --checkpoint checkpoints/DuetHarness/dbbench \
    --benchmark dbbench --split test --limit 300
```

## Repository Layout

```
DuetHarness/
├── assets/            figures
├── duet/
│   ├── config.py      paths, service URLs, model identities
│   ├── envs/          WebShop, ALFWorld, and DBBench runtimes
│   ├── harness/       spec, hooks, patch validator, sandbox, h0
│   ├── rollout/       episode loop, samplers, trajectories
│   ├── phase_e/       evidence packets, editor, paired reward, cold start
│   ├── eval/          evaluation and the held-out test
│   ├── train/         SFT, Phase-E, Phase-P, alternating loop
│   └── scripts/       environment services
├── scripts/           data download and preparation
├── patches/           upstream WebShop patch
└── tests/
```


## Installation

Linux, Python 3.12. Training and sampling run on
[Tinker](https://tinker-console.thinkingmachines.ai); no local GPU is required.

```bash
CONDA_ROOT=$HOME/anaconda3 bash scripts/setup_env.sh   # conda env `duet`
conda activate duet
python -m duet.scripts.check_tinker
```

ALFWorld uses a second environment:

```bash
CONDA_ROOT=$HOME/anaconda3 bash scripts/setup_alfworld_env.sh
```

DBBench uses the `duet` environment. The default engine is in-process SQLite
(one memory database per episode). `--engine mysql` is optional and needs
`DUET_DBBENCH_MYSQL_*`.

Put secrets in a git-ignored `.env` at the repo root:

```
TINKER_API_KEY=...
DUET_EDITOR_BASE_URL=...   # OpenAI-compatible teacher, used for cold start
DUET_EDITOR_API_KEY=...
DUET_EDITOR_MODEL=...
```

## Data

```bash
# WebShop
bash scripts/setup_webshop_repo.sh
python scripts/download_webshop_raw.py    # ~5.7 GB
python scripts/prepare_webshop_data.py
python scripts/build_webshop_documents.py && bash scripts/build_webshop_index.sh
python scripts/verify_webshop_data.py

# ALFWorld
python scripts/download_alfworld_raw.py
python scripts/prepare_alfworld_data.py && python scripts/verify_alfworld_data.py

# DBBench (AgentBench official files; ~16 MB)
python scripts/download_dbbench_raw.py
python scripts/prepare_dbbench_data.py && python scripts/verify_dbbench_data.py
```

Official splits. The training pool is cut into a cold-start SFT subset and a
disjoint RL subset: WebShop `test` / `dev` / `train_sft` / `train_rl`; ALFWorld
adds `test_seen` and `test_unseen`. DBBench keeps the official 300-task `test`,
builds a 200-task `valid` (official Dev 60 plus 140 stratified pool extras),
and splits the remaining unique pool 50/50 into `train_sft` / `train_rl`
(2,316 each).

## Training

Every entry point takes `--benchmark {webshop,alfworld,dbbench}`. Start the
environment service first and leave it running (WebShop takes about a minute
to boot; DBBench is immediate).

```bash
python -m duet.scripts.serve_webshop --slots 32       # in `duet`
python -m duet.scripts.serve_alfworld --slots 16      # in `alfworld`
python -m duet.scripts.serve_dbbench --slots 32       # in `duet`
```

**1. Cold-start the editor (θ₀).** Collect editing demonstrations, then
SFT. Most of the collection budget is spent under h₀; the rest uses
intentionally degraded harnesses so the corpus also covers `delete_hook` and
`set_param`.

```bash
python -m duet.phase_e.collect --benchmark {webshop,alfworld,dbbench} --dry-run
python -m duet.phase_e.collect --benchmark {webshop,alfworld,dbbench} --out runs/coldstart_{webshop,alfworld,dbbench}
python -m duet.train.sft --data runs/coldstart_{webshop,alfworld,dbbench}/sft_candidates.jsonl
```

`sft` prints a `state_path` (`tinker://...`). That is θ₀.

**2. Run the alternating loop.**

```bash
python -m duet.train.loop \
    --benchmark {webshop,alfworld,dbbench} \
    --editor-state tinker://.../weights/sft-... \
    --out runs/duet_{webshop,alfworld,dbbench}
```

Reported runs use T = 10 rounds, K = 8 candidates per packet, α = 0.5,
ρ = 0.8, early stopping after 4 rounds with patience 3, and 200-task
validation. Each round writes `phase_e`, `eval_e`, `phase_p`, `eval_p`. Rerun
the same command to resume from `state.json`.

## Evaluation

```bash
python -m duet.eval.run_eval --benchmark {webshop,alfworld,dbbench} --split {dev,valid} --limit 200
python -m duet.eval.run_test --run runs/duet_{webshop,alfworld,dbbench}
```

`run_eval` and `run_test` go through Tinker. To score a downloaded checkpoint
on this machine, use `run_local` — see [Checkpoints](#checkpoints).

```bash
pytest tests/
```

Live-service tests skip when the environment service is not running.

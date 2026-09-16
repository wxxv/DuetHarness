# DuetHarness substrate (WebShop)

A complete path — **task → environment service → harness hook → policy sample → trajectory → verifier reward** — with no training. Phase-E's reward (install a patch → rerun $B_i$ and $B_i^+$ → compute $\Delta_B$) and Phase-P's rollouts both reuse this episode state machine.

## One conda environment

`scripts/setup_env.sh` builds `duet`. The WebShop runtime and the training loop live in it, about 2.8 GB.

Two install steps are ordered on purpose. **Install torch first, and use the CPU wheel**: nothing here needs a GPU — Tinker computes remotely, and WebShop's top-level `import torch` is only used when `get_image=1` (reading product image features), which the text environment never enables. Pinning `torch>=2.10` first stops `tinker-cookbook`'s resolver from pulling several GB of CUDA wheels from PyPI. **`tinker-cookbook` before pyserini**: it pins `transformers<=5.5.4`, while pyserini only needs the package to import. Reverse the order and you download a newer version only to downgrade it.

The script also papers over two upstream packaging bugs. The pyserini 0.17.0 wheel is `py3-none-any` and ships the Anserini/Lucene 8 fat jar; installing it with `--no-deps` keeps the official BM25 behaviour while skipping `nmslib` and `lightgbm`, which no longer build on Python 3.12. It also dumps its own `tests` package at the top of site-packages. That is a regular package and it shadows this repo's `tests/` (a namespace package always loses to a regular one), so the script deletes it after install. `tests/__init__.py` is the other half of the same defence.

`selenium` is installed and never used: `web_agent_site.envs.__init__` transitively imports the browser environments, so it has to be importable.

## Running it

```bash
conda activate duet

# 1) environment service; ~62s cold start / ~14 GB resident
python -m duet.scripts.serve_webshop --slots 32

# 2) confirm Tinker is reachable (needs TINKER_API_KEY)
python -m duet.scripts.check_tinker

# 3) default baseline J(φ0, h0)
python -m duet.eval.run_eval --split dev --limit 200 --concurrency 16

# free reference: keyword-search floor
python -m duet.eval.run_eval --split dev --limit 200 --sampler heuristic
```

Tests: `pytest tests/` (`tests/test_env_service_live.py` skips when the service is down).

## Non-LLM floor

`--sampler heuristic` only "searches once with content words from the instruction, opens the first result, and buys". It never picks product options. It exists for two reasons: it walks the whole measurement path for free, so bugs in reporting do not wait for a paid run to appear; and it pins a reference. WebShop's shaped reward gives partial credit for "bought something roughly related", so the heuristic's shaped score is mostly a gift. **A policy's shaped score only counts as shopping skill if it clearly beats this floor.**

## Measured runtime contracts

**Environment concurrency: serial is fastest.** After the page cache is warm, serial throughput is highest, and every extra thread is slower, independent of the order the settings are run. The shared Lucene searcher and BeautifulSoup rendering contend rather than overlap. So `max_env_workers` defaults to 1; `num_slots` is still 32 because an episode spends most of its time waiting on the policy, not in the environment. Reproduce the scan with `python -m duet.scripts.bench_env_concurrency`.

**Cold start does not depend on product count.** `--num-products 100` still takes 62s because `load_products` reads all 5.5 GB of `items_shuffle.json` and then truncates; after the cut, only one goal remains, so it cannot exercise real task indices. There is no "small fast mode" — only a resident service.

**Two upstream pitfalls are already handled.** `WebAgentTextEnv.reset(session=i)` uses `str(i)` as the key in `SimServer.user_sessions`, so two concurrent episodes on the same task share one session dict. Phase-P samples K trajectories per task and will hit this; each slot carries its own `session_prefix`. `SimServer.assigned_instruction_text` is a server-global field that, once set, rewrites the instruction of **every** session. The code never sets it, and an assertion guards it.

**The renderer is `qwen3_5_disable_thinking`, not the recommended `qwen3_5`.** The former prefills an empty `<think>\n\n</think>` after `<|im_start|>assistant`, so the model emits an action immediately. WebShop replays the full history every turn and completion tokens are billed per turn; leaving a reasoning chain in would dominate the bill. The multi-turn layout is standard ChatML, so history replay is stable. `tests/test_renderer.py` holds this contract and needs no API key — rendering is entirely local.

**Strip template tags from the instruction text.** `search_page.html` renders `<h4>Instruction: <br>{{ instruction_text }}</h4>`, and upstream scrapes that heading to recover the instruction, so it arrives with an `Instruction: ` prefix. Leave it on and every episode's recorded task text disagrees with what the policy actually saw.

## Information boundary

A harness hook may see only what the policy sees at the same time. The verifier's target (asin, required attributes, goal options, structured `price_upper`) never enters the hook context. The price cap is a near-boundary case: it is written in `instruction_text` ("price lower than 80.00 dollars"), so the policy can read it and a hook is welcome to parse the same string; what is blocked is the verifier's pre-parsed float.

Three independent defences, all tested (`tests/test_info_boundary.py`):

1. **Wire protocol** — the environment service never sends gold to the training process; `verbose_info` is filled only when the episode has ended and no further hook will fire.
2. **Constructor** — `duet/harness/context.py` is the only ctx construction entry point and assembles only policy-visible fields.
3. **Runtime** — probes are installed at all five hook points and a full episode is run to inspect the ctx that is actually received. This is the regression guard: if a field is later added to the context and nobody remembers this file, the test still fails.

Value-level leak detection is not possible here, because gold values already appear legally on the screen — the target asin is a clickable button in the search results, and its attributes are words in the product name. What is actually asserted: **no signal that identifies "which candidate the verifier will accept" is present** (`r_type` / `r_att` / `r_option` / `r_price` / reward / success).

## The episode state machine does not sample

```python
episode = WebShopEpisode(task, spec, env)
decision = await episode.start()            # Decision(messages=...)
state = await episode.submit(action_text)    # Decision | EpisodeFinished
```

That property lets the same episode logic serve three callers whose sampling is completely different: Phase-P training (Tinker owns token-level sampling), Phase-E reward (a frozen policy reruns a whole batch), and evaluation plus unit tests (a scripted sampler). Inline the sampling and Phase-E would have to rewrite the episode logic; once the two copies drift, measured patch gains stop being trustworthy.

## Five hook sites and their effects

| hook | When it fires | Permitted effects |
| --- | --- | --- |
| `on_episode_start` | after reset | `inject_guidance` |
| `on_before_decision` | before each sample | `inject_guidance`, `transform_context` |
| `on_before_action` | after the action is parsed, before `env.step` | `normalize_action`, `block_and_reprompt` |
| `on_after_feedback` | after `env.step` | `inject_guidance`, `transform_context` |
| `on_before_commit` | only when the action is a terminal submit (`click[buy now]`) | `normalize_action`, `block_and_reprompt` |

There is no effect type for `update_memory` in the paper: hooks share a per-episode notepad `nb` and mutate it directly, which is more general than an effect that can only write memory. `allocate_budget` is deliberately withheld — a hook that can raise its own budget at runtime would break the uniform hard budget. Budget changes go only through `set_param` at patch time, where they are range-checked.

The action protocol (`ACTION_PROTOCOL` in `duet/rollout/episode.py`) is **not editable**: it is environment API documentation, not harness policy. Without it the policy cannot interact at all, so every `delete_hook` would collapse to zero reward for reasons unrelated to the deleted hook.

Beyond syntax it also states three shop mechanics: only the search page has a search bar (a `search` issued elsewhere is ignored entirely; click `Back to Search` first), result pages must be clicked by product id rather than product name, and `Buy Now` exists only on a product page. Those three were forced by the first pilot — most unrecognised actions were `search` on a result page, and the wasted turns drowned every other signal.

The split is: **mechanics belong to the protocol, strategy belongs to the harness**. Spending the editor's search budget to rediscover "you cannot search on a result page" is not a valuable harness improvement; it is filling a hole in the API docs. "Check required options before buying", "compare against the price cap", and "remember products already seen" are strategy, and those are left for the editor. After the three mechanics were added, unrecognised actions dropped sharply and the failure mass moved onto options and attributes — the actual strategy problems.

## What $h_0$ deliberately leaves open

$h_0$ explains the shopping strategy, pulls the policy back when it drifts, and tells it when the environment ignored an action. What it deliberately does not do (the sites Harness-R1 already showed are worth patching on WebShop): it does not check required options before Buy Now (WebShop's most common failure), it does not check the price cap in the instruction, it does not remember products already seen so loops are allowed, and it does not rewrite the query when results are irrelevant.

`tests/test_episode.py::test_h0_does_not_stop_a_premature_buy` locks that gap. If $h_0$ ever starts blocking this, Phase-E loses its most obvious improvement and the reward signal becomes much sparser.

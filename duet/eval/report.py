"""Turning a batch of trajectories into the numbers that decide the next step.

Two things matter beyond the headline score. The failure taxonomy says *where*
the policy loses reward, which is what the editor will be asked to fix and
therefore what determines whether a patch has anything to bite on. The cost
block says what one episode costs, which is what sets the affordable scale of
Phase-E and Phase-P.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from statistics import mean
from typing import Any, Iterable, Sequence

from duet.rollout.trajectory import TERMINAL_END_REASONS, Trajectory

# Failure buckets. The first four read WebShop's verifier components, so they name
# the specific requirement a purchase missed; they cannot apply to a benchmark
# whose reward is a single bit. `no_purchase` keeps its name because it is written
# into every report under `runs/`.
FAILURE_WRONG_PRODUCT = "bought_wrong_product"
FAILURE_MISSING_OPTION = "missing_required_option"
FAILURE_MISSING_ATTRIBUTE = "missing_required_attribute"
FAILURE_OVER_BUDGET = "over_price_ceiling"
FAILURE_NO_PURCHASE = "no_purchase"
#: A terminal episode that still scored below 1.0 with no components to blame it
#: on. Reachable in principle -- an environment could declare an episode over and
#: award nothing -- and worth a bucket of its own so it is visible rather than
#: filed under a WebShop failure it is not.
FAILURE_INCOMPLETE = "ended_without_success"
SUCCESS = "success"


def classify(trajectory: Trajectory) -> str:
    """The single most informative reason this episode fell short of 1.0.

    Two shapes of failure, and which one a benchmark can produce follows from its
    reward. An episode that never reached a terminal state is named by what cut it
    short, and that is all a binary-reward benchmark like ALFWorld can report: it
    scores success or nothing, so a terminal episode is a won one and there is no
    partial credit to attribute. WebShop's shaped reward has components, so a
    purchase that scored below 1.0 is attributed to the one that failed, ordered
    by how far upstream the mistake is -- buying the wrong product makes the
    option and attribute components moot, so it is reported instead of them.
    """
    if trajectory.end_reason not in TERMINAL_END_REASONS:
        return f"{FAILURE_NO_PURCHASE}:{trajectory.end_reason}"
    if trajectory.success:
        return SUCCESS
    info = trajectory.verifier_info
    if not any(key in info for key in ("r_type", "r_price", "r_option", "r_att")):
        # No component breakdown to attribute to. Naming the end reason is more
        # use than "unattributed", which would be the whole bucket.
        return f"{FAILURE_INCOMPLETE}:{trajectory.end_reason}"
    if float(info.get("r_type", 0.0)) < 1.0:
        return FAILURE_WRONG_PRODUCT
    if float(info.get("r_price", 1.0)) < 1.0:
        return FAILURE_OVER_BUDGET
    if float(info.get("r_option", 1.0)) < 1.0:
        return FAILURE_MISSING_OPTION
    if float(info.get("r_att", 1.0)) < 1.0:
        return FAILURE_MISSING_ATTRIBUTE
    return "unattributed_partial_credit"


@dataclass(frozen=True)
class TokenPrices:
    """Dollars per million tokens. Zero means "unknown", so cost reads as zero.

    Sampling and training are billed separately by Tinker, and cached prompt
    tokens are cheaper than fresh ones. Multi-turn WebShop replays its whole
    history every turn, so the cache hit rate is the single biggest lever on cost
    and is reported rather than assumed.
    """

    prompt_per_mtok: float = 0.0
    cached_prompt_per_mtok: float = 0.0
    completion_per_mtok: float = 0.0

    def cost(self, prompt: int, cached: int, completion: int) -> float:
        fresh = max(0, prompt - cached)
        return (
            fresh * self.prompt_per_mtok
            + cached * self.cached_prompt_per_mtok
            + completion * self.completion_per_mtok
        ) / 1_000_000


def summarise(
    trajectories: Sequence[Trajectory],
    *,
    wall_seconds: float,
    usage: dict[str, Any] | None = None,
    prices: TokenPrices | None = None,
    label: str = "",
) -> dict[str, Any]:
    """The full report for one (policy, harness) pair on one split."""
    if not trajectories:
        return {"label": label, "episodes": 0}

    prices = prices or TokenPrices()
    usage = usage or {}
    n = len(trajectories)
    rewards = [t.reward for t in trajectories]
    purchased = [t for t in trajectories if t.end_reason in TERMINAL_END_REASONS]
    # Computed once: `runtime_signals` walks every turn, and the effort block used
    # to call it twice per trajectory.
    signals = [t.runtime_signals() for t in trajectories]
    adapter = trajectories[0].adapter()

    prompt_tokens = int(usage.get("prompt_tokens") or sum(t.prompt_tokens for t in trajectories))
    completion_tokens = int(
        usage.get("completion_tokens") or sum(t.completion_tokens for t in trajectories)
    )
    cached_tokens = int(usage.get("cached_prompt_tokens") or 0)
    total_cost = prices.cost(prompt_tokens, cached_tokens, completion_tokens)

    failures = Counter(classify(t) for t in trajectories)
    hook_effects: Counter[str] = Counter()
    hook_failures: Counter[str] = Counter()
    for trajectory in trajectories:
        hook_effects.update(trajectory.hook_stats.get("effects") or {})
        hook_failures.update(trajectory.hook_stats.get("failures") or {})

    return {
        "label": label,
        "episodes": n,
        "harness": {
            "name": trajectories[0].harness_name,
            "fingerprint": trajectories[0].harness_fingerprint,
        },
        "score": {
            # WebShop's headline metric is the shaped score; success is the
            # stricter reward == 1.0, which is what the paper-level numbers quote.
            # On a binary-reward benchmark the two coincide by construction, and
            # both are still reported so one reader works for either.
            "shaped_mean": round(mean(rewards), 4),
            "success_rate": round(sum(1 for t in trajectories if t.success) / n, 4),
            "binary_reward": adapter.binary_reward,
            # `purchase_rate` keeps WebShop's word for it, because it names the key
            # in every report under `runs/`. It counts episodes the environment
            # itself declared over, which on ALFWorld means the task was completed.
            "purchase_rate": round(len(purchased) / n, 4),
            "shaped_mean_given_purchase": (
                round(mean([t.reward for t in purchased]), 4) if purchased else 0.0
            ),
            "zero_reward_rate": round(sum(1 for r in rewards if r == 0.0) / n, 4),
        },
        "effort": {
            "env_steps_mean": round(mean([t.env_steps for t in trajectories]), 2),
            "turns_mean": round(mean([t.num_turns for t in trajectories]), 2),
            "unrecognised_mean": round(mean([r["unrecognised_actions"] for r in signals]), 2),
            "blocked_mean": round(mean([r["blocked_actions"] for r in signals]), 2),
            # The benchmark's own progress flags, whatever it calls them. WebShop's
            # `reached_item_page_rate` keeps its name and value; ALFWorld reports
            # whether the robot ever picked anything up.
            **{
                f"{flag}_rate": round(sum(1 for r in signals if r[flag]) / n, 4)
                for flag in adapter.signal_flags
            },
        },
        "failures": dict(failures.most_common()),
        "end_reasons": dict(Counter(t.end_reason for t in trajectories).most_common()),
        "harness_activity": {
            "effects": dict(hook_effects.most_common()),
            "failures": dict(hook_failures.most_common()),
            "overhead_ms_mean": round(
                mean([float(t.hook_stats.get("overhead_ms") or 0.0) for t in trajectories]), 3
            ),
        },
        "cost": {
            "wall_seconds": round(wall_seconds, 1),
            "wall_seconds_per_episode": round(wall_seconds / n, 2),
            "episodes_per_hour": round(3600 * n / wall_seconds, 1) if wall_seconds else 0.0,
            "sampler_requests": int(usage.get("requests") or sum(t.num_turns for t in trajectories)),
            "prompt_tokens": prompt_tokens,
            "cached_prompt_tokens": cached_tokens,
            "cache_hit_rate": round(cached_tokens / prompt_tokens, 4) if prompt_tokens else 0.0,
            "completion_tokens": completion_tokens,
            "prompt_tokens_per_episode": round(prompt_tokens / n, 1),
            "completion_tokens_per_episode": round(completion_tokens / n, 1),
            "usd_total": round(total_cost, 4),
            "usd_per_episode": round(total_cost / n, 6),
            "usd_per_1k_episodes": round(1000 * total_cost / n, 2),
        },
        "errors": [t.error for t in trajectories if t.error][:5],
    }


def go_no_go(report: dict[str, Any], *, low: float = 0.10, high: float = 0.60) -> dict[str, Any]:
    """Whether the baseline leaves room for a patch to show a measurable gain.

    Phase-E learns from $\\Delta_B$, the change in batch performance a patch
    causes. At a success rate near zero almost no patch moves a single episode; at
    a rate near one there is nothing left to move. Either way the editor's GRPO
    advantages within a group collapse to zero and it receives no gradient. The
    shaped score is the more sensitive of the two, so a run that fails on success
    rate but has a mid-range shaped score is a softer warning than one where both
    are pinned.
    """
    success = float(report["score"]["success_rate"])
    shaped = float(report["score"]["shaped_mean"])
    zero = float(report["score"]["zero_reward_rate"])

    verdict = "go"
    notes: list[str] = []
    if success < low:
        verdict = "no-go"
        notes.append(
            f"success rate {success:.3f} is below {low:.2f}: too few episodes can be flipped "
            "for a patch's gain to rise above noise"
        )
    elif success > high:
        verdict = "no-go"
        notes.append(
            f"success rate {success:.3f} is above {high:.2f}: little headroom, so most patches "
            "will measure as neutral"
        )
    # Both of the notes below reason about partial credit, which only exists if the
    # reward is shaped. On a binary benchmark `shaped_mean` *is* the success rate,
    # so saying it is "nearly binary" or "still varies" would be noise dressed as
    # a diagnosis. Older reports predate the flag and were all shaped.
    shaped_reward = not bool(report["score"].get("binary_reward", False))
    if shaped_reward and zero > 0.85:
        notes.append(
            f"{zero:.0%} of episodes score exactly zero, so even the shaped score is nearly "
            "binary; consider raising max_steps or strengthening h0 before Phase-E"
        )
    if shaped_reward and verdict == "no-go" and 0.15 <= shaped <= 0.85:
        notes.append(
            f"shaped score {shaped:.3f} is mid-range, so partial credit still varies across "
            "episodes; a shaped-only Phase-E signal may survive where success rate cannot"
        )
    if verdict == "go":
        notes.append(
            f"success {success:.3f} and shaped {shaped:.3f} both sit in the band where a patch "
            "can move measurable numbers of episodes"
        )
    return {"verdict": verdict, "success_rate": success, "shaped_mean": shaped, "notes": notes}


def format_report(report: dict[str, Any], verdict: dict[str, Any] | None = None) -> str:
    """A compact console rendering."""
    if not report.get("episodes"):
        return "no episodes"
    score = report["score"]
    # Under a binary reward every line but the success rate is that same rate
    # again, or the constant 1.0. The keys stay in the JSON so one reader works
    # for either benchmark, but printing four restatements of one number invites
    # reading them as four findings. A shaped reward keeps all five, in the order
    # it has always had them, with the shaped mean as the headline.
    score_lines = [f"  success rate           {score['success_rate']:.4f}"]
    if not score.get("binary_reward"):
        score_lines = [
            f"  shaped mean            {score['shaped_mean']:.4f}",
            *score_lines,
            f"  purchase rate          {score['purchase_rate']:.4f}",
            f"  shaped | purchased     {score['shaped_mean_given_purchase']:.4f}",
            f"  zero reward rate       {score['zero_reward_rate']:.4f}",
        ]
    lines = [
        f"{report['label'] or 'eval'}: {report['episodes']} episodes "
        f"on harness {report['harness']['name']} ({report['harness']['fingerprint']})",
        "",
        "score",
        *score_lines,
        "",
        "effort",
        f"  env steps / episode    {report['effort']['env_steps_mean']:.2f}",
        f"  turns / episode        {report['effort']['turns_mean']:.2f}",
        f"  unrecognised / episode {report['effort']['unrecognised_mean']:.2f}",
    ]
    # The progress flags are the benchmark's own, so they are printed by name
    # rather than looked up under one benchmark's key.
    for key, value in report["effort"].items():
        if key.endswith("_rate"):
            lines.append(f"  {key[:-5].replace('_', ' '):<22} {float(value):.4f}")
    lines += [
        "",
        "failure distribution",
    ]
    for name, count in report["failures"].items():
        lines.append(f"  {name:<40} {count:>5}  {count / report['episodes']:.3f}")
    cost = report["cost"]
    lines += [
        "",
        "cost",
        f"  wall clock             {cost['wall_seconds']:.1f}s "
        f"({cost['wall_seconds_per_episode']:.2f}s/episode, {cost['episodes_per_hour']:.0f}/hour)",
        f"  sampler requests       {cost['sampler_requests']}",
        f"  prompt tokens          {cost['prompt_tokens']:,} "
        f"({cost['prompt_tokens_per_episode']:.0f}/episode, {cost['cache_hit_rate']:.1%} cached)",
        f"  completion tokens      {cost['completion_tokens']:,} "
        f"({cost['completion_tokens_per_episode']:.0f}/episode)",
        f"  usd                    {cost['usd_total']:.4f} total, "
        f"{cost['usd_per_episode']:.6f}/episode, {cost['usd_per_1k_episodes']:.2f}/1k episodes",
        "",
        "harness activity",
        f"  effects                {report['harness_activity']['effects']}",
        f"  hook failures          {report['harness_activity']['failures']}",
        f"  overhead / episode     {report['harness_activity']['overhead_ms_mean']:.3f} ms",
    ]
    if report["errors"]:
        lines += ["", "errors", *(f"  {e}" for e in report["errors"])]
    if verdict:
        lines += ["", f"verdict: {verdict['verdict'].upper()}", *(f"  {n}" for n in verdict["notes"])]
    return "\n".join(lines)


def scale_projection(report: dict[str, Any], *, episodes: Iterable[int]) -> list[dict[str, Any]]:
    """Extrapolate wall clock and dollars to the episode counts a phase needs."""
    cost = report["cost"]
    per_episode_seconds = float(cost["wall_seconds_per_episode"])
    per_episode_usd = float(cost["usd_per_episode"])
    return [
        {
            "episodes": count,
            "hours": round(count * per_episode_seconds / 3600, 2),
            "usd": round(count * per_episode_usd, 2),
        }
        for count in episodes
    ]

"""The arithmetic behind "would this group rank the same way twice?"."""

from __future__ import annotations

import random

import pytest

from duet.phase_e.calibrate import flat_group_table, reproducibility
from duet.phase_e.reliability import (
    centre,
    kendall_tau,
    pearson,
    predicted_noise,
    reliability_of,
)


def noisy_groups(
    *, sigma_effect: float, sigma_noise: float, groups: int, k: int, replicates: int, seed: int
) -> list[list[list[float]]]:
    """Groups whose signal-to-noise ratio is known, to check the estimator against."""
    rng = random.Random(seed)
    built = []
    for _ in range(groups):
        group = []
        for _ in range(k):
            effect = rng.gauss(0.0, sigma_effect)
            group.append([effect + rng.gauss(0.0, sigma_noise) for _ in range(replicates)])
        built.append(group)
    return built


class TestPearson:
    def test_a_perfect_line_correlates_at_one(self):
        assert pearson([1.0, 2.0, 3.0], [2.0, 4.0, 6.0]) == pytest.approx(1.0)

    def test_a_mirrored_line_correlates_at_minus_one(self):
        assert pearson([1.0, 2.0, 3.0], [-2.0, -4.0, -6.0]) == pytest.approx(-1.0)

    def test_a_constant_side_has_no_correlation_rather_than_a_zero_division(self):
        assert pearson([1.0, 1.0, 1.0], [1.0, 2.0, 3.0]) == 0.0

    def test_mismatched_lengths_do_not_raise(self):
        assert pearson([1.0, 2.0], [1.0]) == 0.0


class TestKendallTau:
    def test_an_identical_ordering_agrees_completely(self):
        assert kendall_tau([3.0, 1.0, 2.0], [30.0, 10.0, 20.0]) == pytest.approx(1.0)

    def test_a_reversed_ordering_disagrees_completely(self):
        assert kendall_tau([1.0, 2.0, 3.0], [3.0, 2.0, 1.0]) == pytest.approx(-1.0)

    def test_one_swapped_pair_lands_between(self):
        tau = kendall_tau([1.0, 2.0, 3.0], [1.0, 3.0, 2.0])
        assert 0.0 < tau < 1.0

    def test_a_side_that_is_entirely_tied_yields_zero(self):
        assert kendall_tau([1.0, 1.0, 1.0], [1.0, 2.0, 3.0]) == 0.0


class TestCentre:
    def test_deviations_sum_to_zero(self):
        assert sum(centre([0.1, 0.2, 0.6])) == pytest.approx(0.0)

    def test_a_shared_offset_drops_out(self):
        """The shared baseline is exactly such an offset, which is why it cancels."""
        assert centre([0.1, 0.2, 0.6]) == pytest.approx(centre([1.1, 1.2, 1.6]))


class TestReliability:
    def test_it_recovers_a_known_signal_to_noise_ratio(self):
        sigma_effect, sigma_noise = 0.055, 0.044
        stats = reliability_of(
            noisy_groups(
                sigma_effect=sigma_effect,
                sigma_noise=sigma_noise,
                groups=400,
                k=8,
                replicates=2,
                seed=7,
            )
        )
        expected = sigma_effect**2 / (sigma_effect**2 + sigma_noise**2)
        assert stats["reliability"] == pytest.approx(expected, abs=0.05)
        assert stats["signal_correlation"] == pytest.approx(expected**0.5, abs=0.05)
        assert stats["sigma_noise"] == pytest.approx(sigma_noise, abs=0.006)
        assert stats["sigma_effect"] == pytest.approx(sigma_effect, abs=0.012)

    def test_pure_noise_reads_as_no_reliability(self):
        stats = reliability_of(
            noisy_groups(
                sigma_effect=0.0, sigma_noise=0.05, groups=300, k=8, replicates=2, seed=11
            )
        )
        assert stats["reliability"] == pytest.approx(0.0, abs=0.08)
        assert stats["sigma_effect"] == pytest.approx(0.0, abs=0.01)

    def test_a_noiseless_measurement_reproduces_exactly(self):
        stats = reliability_of(
            noisy_groups(
                sigma_effect=0.05, sigma_noise=0.0, groups=100, k=6, replicates=2, seed=3
            )
        )
        assert stats["reliability"] == pytest.approx(1.0, abs=1e-6)
        assert stats["top1_agreement"] == pytest.approx(1.0)
        assert stats["kendall_tau"] == pytest.approx(1.0)

    def test_the_between_group_spread_cannot_carry_the_correlation(self):
        """Groups offset from each other, but noise-only within: reliability is zero.

        Pooling raw rewards would report near-perfect reliability here, since the
        offsets dominate. GRPO never sees them, so centring must happen first.
        """
        rng = random.Random(5)
        groups = []
        for index in range(200):
            offset = index * 0.5
            groups.append([[offset + rng.gauss(0, 0.05) for _ in range(2)] for _ in range(6)])
        assert reliability_of(groups)["reliability"] == pytest.approx(0.0, abs=0.1)

    def test_groups_too_small_to_rank_are_dropped(self):
        assert reliability_of([[[0.1, 0.2]]])["groups"] == 0

    def test_no_groups_at_all_is_reported_rather_than_raised(self):
        stats = reliability_of([])
        assert stats["groups"] == 0
        assert stats["reliability"] == 0.0


class TestPredictedNoise:
    def test_it_matches_the_hand_computed_value_at_the_registered_setting(self):
        # (0.5^2 + 0.5^2) * 0.2503^2 / 16
        assert predicted_noise(0.2503, 16, 0.5) == pytest.approx(0.04425, abs=1e-5)

    def test_a_one_sided_reward_carries_more_noise_than_an_averaged_one(self):
        """alpha=1 spends the whole reward on one batch, so it averages nothing away."""
        assert predicted_noise(0.25, 16, 1.0) > predicted_noise(0.25, 16, 0.5)

    def test_it_falls_as_the_batch_grows(self):
        assert predicted_noise(0.25, 64, 0.5) < predicted_noise(0.25, 16, 0.5)

    def test_an_empty_batch_has_no_noise_rather_than_dividing_by_zero(self):
        assert predicted_noise(0.25, 0, 0.5) == 0.0


class TestFlatGroups:
    def test_a_task_that_never_moves_is_flat_at_every_group_size(self):
        rows = flat_group_table([[0.0] * 8])
        assert all(row["flat_rate"] == 1.0 for row in rows)
        assert all(row["all_zero_rate"] == 1.0 for row in rows)

    def test_a_constant_nonzero_task_is_flat_but_counted_apart(self):
        rows = flat_group_table([[0.5] * 8])
        assert all(row["all_equal_nonzero_rate"] == 1.0 for row in rows)
        assert all(row["all_zero_rate"] == 0.0 for row in rows)

    def test_flatness_can_only_fall_as_the_group_grows(self):
        """More episodes are more chances to differ, never fewer."""
        rows = flat_group_table([[0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0]])
        rates = [row["flat_rate"] for row in rows]
        assert rates == sorted(rates, reverse=True)

    def test_a_task_with_one_odd_repeat_out_of_eight(self):
        # k=2 is flat unless the odd repeat is drawn: C(7,2)/C(8,2) = 21/28.
        rows = flat_group_table([[0.0] * 7 + [0.5]], group_sizes=(2, 8))
        assert rows[0]["flat_rate"] == pytest.approx(0.75)
        assert rows[1]["flat_rate"] == 0.0

    def test_trainable_share_is_the_complement(self):
        for row in flat_group_table([[0.0, 0.5, 0.0, 0.0]]):
            assert row["trainable_share"] == pytest.approx(1 - row["flat_rate"])

    def test_single_observation_tasks_carry_no_information_and_are_dropped(self):
        assert flat_group_table([[0.3]]) == []


class TestReproducibility:
    def test_identical_reruns_report_full_reproducibility(self):
        stats = reproducibility([[0.4, 0.4], [0.0, 0.0], [1.0, 1.0]])
        assert stats["identical_rate"] == 1.0
        assert stats["max_spread"] == 0.0

    def test_a_single_diverging_task_is_visible_in_the_rate_and_the_spread(self):
        stats = reproducibility([[0.4, 0.4], [0.0, 0.5]])
        assert stats["identical_rate"] == pytest.approx(0.5)
        assert stats["max_spread"] == pytest.approx(0.5)

    def test_it_reports_emptiness_rather_than_raising(self):
        assert reproducibility([])["tasks"] == 0

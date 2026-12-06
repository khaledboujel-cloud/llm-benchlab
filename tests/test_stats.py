from __future__ import annotations

import pytest

from benchlab.stats import bootstrap_mean, paired_bootstrap


def test_bootstrap_mean_is_deterministic_for_a_seed() -> None:
    values = [0.0, 1.0] * 50
    first = bootstrap_mean(values, resamples=500, seed=7)
    second = bootstrap_mean(values, resamples=500, seed=7)
    assert first == second
    assert first.estimate == pytest.approx(0.5)
    assert first.low < first.estimate < first.high
    assert first.n == 100


def test_bootstrap_mean_with_zero_variance_is_degenerate() -> None:
    interval = bootstrap_mean([1.0] * 20, resamples=200)
    assert interval.low == pytest.approx(1.0)
    assert interval.high == pytest.approx(1.0)


def test_bootstrap_mean_rejects_empty_samples() -> None:
    with pytest.raises(ValueError):
        bootstrap_mean([])


def test_paired_bootstrap_identical_models() -> None:
    result = paired_bootstrap([1.0, 0.0, 1.0], [1.0, 0.0, 1.0], resamples=300)
    assert result.estimate == 0.0
    assert result.low == 0.0
    assert result.high == 0.0
    assert result.p_value == pytest.approx(1.0)
    assert result.ties == 3


def test_paired_bootstrap_clear_winner_is_significant() -> None:
    result = paired_bootstrap([1.0] * 30, [0.0] * 30, resamples=500)
    assert result.estimate == pytest.approx(1.0)
    assert result.p_value < 0.01
    assert result.wins == 30
    assert result.losses == 0


def test_paired_bootstrap_requires_equal_lengths() -> None:
    with pytest.raises(ValueError):
        paired_bootstrap([1.0, 0.0], [1.0])
    with pytest.raises(ValueError):
        paired_bootstrap([], [])


def test_interval_format_contains_the_level_and_bounds() -> None:
    interval = bootstrap_mean([0.0, 1.0, 1.0], resamples=100)
    text = interval.format()
    assert "95% CI" in text
    assert "0.6667" in text

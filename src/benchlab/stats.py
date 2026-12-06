"""Statistics small enough to audit.

Accuracy on 1,319 questions is still an estimate. Reporting it without an
interval invites readers to treat a one-point difference as real, so every
single-run number here comes with a bootstrap interval and every comparison
comes from a paired bootstrap test.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass

DEFAULT_RESAMPLES = 2000


@dataclass(frozen=True, slots=True)
class Interval:
    estimate: float
    low: float
    high: float
    level: float
    n: int
    resamples: int

    def format(self, digits: int = 4) -> str:
        return (
            f"{self.estimate:.{digits}f} "
            f"({self.level * 100:.0f}% CI {self.low:.{digits}f}-{self.high:.{digits}f})"
        )


@dataclass(frozen=True, slots=True)
class PairedResult:
    estimate: float
    low: float
    high: float
    p_value: float
    level: float
    n: int
    resamples: int
    wins: int
    ties: int
    losses: int


def _percentile(ordered: Sequence[float], quantile: float) -> float:
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * quantile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def _bootstrap_means(values: Sequence[float], resamples: int, rng: random.Random) -> list[float]:
    n = len(values)
    return [sum(rng.choices(values, k=n)) / n for _ in range(resamples)]


def bootstrap_mean(
    values: Sequence[float],
    *,
    level: float = 0.95,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = 0,
) -> Interval:
    """Percentile bootstrap interval for the mean of ``values``.

    ``values`` are per-item scores (0/1 for accuracy, fractional for F1), so the
    interval describes the benchmark, not just the sample mean.
    """
    if not values:
        raise ValueError("cannot bootstrap an empty sample")
    if not 0 < level < 1:
        raise ValueError("level must be between 0 and 1")
    if resamples < 1:
        raise ValueError("resamples must be positive")
    rng = random.Random(seed)
    means = sorted(_bootstrap_means(values, resamples, rng))
    alpha = (1 - level) / 2
    estimate = sum(values) / len(values)
    return Interval(
        estimate=estimate,
        low=_percentile(means, alpha),
        high=_percentile(means, 1 - alpha),
        level=level,
        n=len(values),
        resamples=resamples,
    )


def paired_bootstrap(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    *,
    level: float = 0.95,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = 0,
) -> PairedResult:
    """Compare two models on the same items.

    Pairing removes the item-difficulty variance that makes two independent
    intervals overlap even when the models differ consistently. The p-value is
    two-sided and comes from resampling the centred differences under the null
    hypothesis of no difference.
    """
    if len(scores_a) != len(scores_b):
        raise ValueError("paired samples must have the same length")
    if not scores_a:
        raise ValueError("cannot compare empty samples")
    if resamples < 1:
        raise ValueError("resamples must be positive")
    diffs = [a - b for a, b in zip(scores_a, scores_b, strict=True)]
    observed = sum(diffs) / len(diffs)
    rng = random.Random(seed)
    means = sorted(_bootstrap_means(diffs, resamples, rng))
    alpha = (1 - level) / 2
    centered = [diff - observed for diff in diffs]
    extreme = sum(
        1 for sample in _bootstrap_means(centered, resamples, rng) if abs(sample) >= abs(observed)
    )
    p_value = (extreme + 1) / (resamples + 1)
    wins = sum(1 for a, b in zip(scores_a, scores_b, strict=True) if a > b)
    losses = sum(1 for a, b in zip(scores_a, scores_b, strict=True) if a < b)
    return PairedResult(
        estimate=observed,
        low=_percentile(means, alpha),
        high=_percentile(means, 1 - alpha),
        p_value=min(1.0, p_value),
        level=level,
        n=len(diffs),
        resamples=resamples,
        wins=wins,
        ties=len(diffs) - wins - losses,
        losses=losses,
    )

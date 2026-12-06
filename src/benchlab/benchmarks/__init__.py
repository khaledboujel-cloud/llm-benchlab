"""Benchmark registry."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from benchlab.benchmarks.base import Benchmark, Item, Score
from benchlab.benchmarks.gsm8k import GSM8KBenchmark
from benchlab.benchmarks.smoke import SmokeBenchmark
from benchlab.config import BenchmarkConfig
from benchlab.errors import ConfigError

_BUILDERS: dict[str, Callable[[dict[str, Any]], Benchmark]] = {
    "gsm8k": GSM8KBenchmark.from_config,
    "smoke": SmokeBenchmark.from_config,
}

BENCHMARK_NAMES = tuple(sorted(_BUILDERS))


def build_benchmark(config: BenchmarkConfig) -> Benchmark:
    builder = _BUILDERS.get(config.name)
    if builder is None:
        raise ConfigError(
            f"unknown benchmark {config.name!r}; available: {', '.join(BENCHMARK_NAMES)}"
        )
    return builder(dict(config.params))


__all__ = [
    "BENCHMARK_NAMES",
    "Benchmark",
    "GSM8KBenchmark",
    "Item",
    "Score",
    "SmokeBenchmark",
    "build_benchmark",
]

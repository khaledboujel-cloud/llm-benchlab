"""Configuration parsing and validation.

Every knob that changes a result is part of the configuration and therefore
part of the run fingerprint. Nothing is read from hidden defaults at call
time, except the API keys, which come from the environment on purpose.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from benchlab.errors import ConfigError
from benchlab.utils import canonical_json, sha256_text

_TOP_LEVEL_KEYS = {"run", "model", "benchmark", "generation", "execution", "cache"}
_RUN_KEYS = {"label", "workdir"}
_MODEL_KEYS = {"type", "name", "label", "params"}
_BENCHMARK_KEYS = {"name", "limit", "params"}
_GENERATION_KEYS = {"temperature", "max_tokens", "seed", "stop"}
_EXECUTION_KEYS = {
    "concurrency",
    "requests_per_second",
    "timeout_s",
    "max_attempts",
    "backoff_base_s",
    "backoff_max_s",
}
_CACHE_KEYS = {"path"}


def _mapping(value: Any, where: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ConfigError(f"{where} must be a mapping, got {type(value).__name__}")
    return value


def _unknown(keys: set[str], allowed: set[str], where: str) -> None:
    extra = sorted(keys - allowed)
    if extra:
        raise ConfigError(f"unknown key(s) in {where}: {', '.join(extra)}")


def _number(value: Any, where: str, *, minimum: float | None = None, strict: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{where} must be a number, got {type(value).__name__}")
    if minimum is not None:
        if strict and value <= minimum:
            raise ConfigError(f"{where} must be greater than {minimum}, got {value}")
        if not strict and value < minimum:
            raise ConfigError(f"{where} must be at least {minimum}, got {value}")
    return float(value)


def _integer(value: Any, where: str, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{where} must be an integer, got {type(value).__name__}")
    if value < minimum:
        raise ConfigError(f"{where} must be at least {minimum}, got {value}")
    return value


@dataclass(frozen=True, slots=True)
class RunSettings:
    label: str
    workdir: Path = Path("runs")

    @classmethod
    def parse(cls, data: Any) -> RunSettings:
        payload = _mapping(data, "run")
        _unknown(set(payload), _RUN_KEYS, "run")
        label = payload.get("label")
        if not isinstance(label, str) or not label.strip():
            raise ConfigError("run.label must be a non-empty string")
        workdir = payload.get("workdir", "runs")
        if not isinstance(workdir, str) or not workdir.strip():
            raise ConfigError("run.workdir must be a non-empty string")
        return cls(label=label.strip(), workdir=Path(workdir))


@dataclass(frozen=True, slots=True)
class ModelConfig:
    type: str
    name: str
    label: str | None = None
    params: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def parse(cls, data: Any) -> ModelConfig:
        payload = _mapping(data, "model")
        _unknown(set(payload), _MODEL_KEYS, "model")
        model_type = payload.get("type")
        name = payload.get("name")
        if not isinstance(model_type, str) or not model_type.strip():
            raise ConfigError("model.type must be a non-empty string")
        if not isinstance(name, str) or not name.strip():
            raise ConfigError("model.name must be a non-empty string")
        label = payload.get("label")
        if label is not None and (not isinstance(label, str) or not label.strip()):
            raise ConfigError("model.label must be a non-empty string when set")
        params = payload.get("params", {})
        return cls(
            type=model_type.strip(),
            name=name.strip(),
            label=label.strip() if isinstance(label, str) else None,
            params=dict(_mapping(params, "model.params")),
        )

    @property
    def display_name(self) -> str:
        return self.label or self.name


@dataclass(frozen=True, slots=True)
class BenchmarkConfig:
    name: str
    limit: int | None = None
    params: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def parse(cls, data: Any) -> BenchmarkConfig:
        payload = _mapping(data, "benchmark")
        _unknown(set(payload), _BENCHMARK_KEYS, "benchmark")
        name = payload.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ConfigError("benchmark.name must be a non-empty string")
        limit = payload.get("limit")
        if limit is not None:
            limit = _integer(limit, "benchmark.limit", minimum=1)
        params = payload.get("params", {})
        return cls(
            name=name.strip(),
            limit=limit,
            params=dict(_mapping(params, "benchmark.params")),
        )


@dataclass(frozen=True, slots=True)
class GenerationConfig:
    temperature: float = 0.0
    max_tokens: int = 1024
    seed: int | None = 0
    stop: tuple[str, ...] = ()

    @classmethod
    def parse(cls, data: Any) -> GenerationConfig:
        payload = _mapping(data, "generation")
        _unknown(set(payload), _GENERATION_KEYS, "generation")
        temperature = _number(payload.get("temperature", 0.0), "generation.temperature", minimum=0)
        if temperature > 2:
            raise ConfigError("generation.temperature must not exceed 2")
        max_tokens = _integer(payload.get("max_tokens", 1024), "generation.max_tokens", minimum=1)
        seed = payload.get("seed", 0)
        if seed is not None:
            seed = _integer(seed, "generation.seed", minimum=0)
        stop = payload.get("stop", ())
        if isinstance(stop, str):
            stop = (stop,)
        if not isinstance(stop, (list, tuple)) or any(
            not isinstance(item, str) or not item for item in stop
        ):
            raise ConfigError("generation.stop must be a list of non-empty strings")
        return cls(
            temperature=temperature,
            max_tokens=max_tokens,
            seed=seed,
            stop=tuple(stop),
        )


@dataclass(frozen=True, slots=True)
class ExecutionConfig:
    concurrency: int = 4
    requests_per_second: float | None = None
    timeout_s: float = 60.0
    max_attempts: int = 3
    backoff_base_s: float = 1.0
    backoff_max_s: float = 30.0

    @classmethod
    def parse(cls, data: Any) -> ExecutionConfig:
        payload = _mapping(data, "execution")
        _unknown(set(payload), _EXECUTION_KEYS, "execution")
        concurrency = _integer(payload.get("concurrency", 4), "execution.concurrency", minimum=1)
        rps = payload.get("requests_per_second")
        if rps is not None:
            rps = _number(rps, "execution.requests_per_second", minimum=0, strict=True)
        timeout_s = _number(
            payload.get("timeout_s", 60.0), "execution.timeout_s", minimum=0, strict=True
        )
        attempts = _integer(payload.get("max_attempts", 3), "execution.max_attempts", minimum=1)
        backoff_base = _number(
            payload.get("backoff_base_s", 1.0), "execution.backoff_base_s", minimum=0
        )
        backoff_max = _number(
            payload.get("backoff_max_s", 30.0), "execution.backoff_max_s", minimum=0
        )
        if backoff_max < backoff_base:
            raise ConfigError("execution.backoff_max_s must be at least execution.backoff_base_s")
        return cls(
            concurrency=concurrency,
            requests_per_second=rps,
            timeout_s=timeout_s,
            max_attempts=attempts,
            backoff_base_s=backoff_base,
            backoff_max_s=backoff_max,
        )


@dataclass(frozen=True, slots=True)
class CacheConfig:
    path: Path = Path(".benchlab/cache.sqlite3")

    @classmethod
    def parse(cls, data: Any) -> CacheConfig:
        payload = _mapping(data, "cache")
        _unknown(set(payload), _CACHE_KEYS, "cache")
        path = payload.get("path", ".benchlab/cache.sqlite3")
        if not isinstance(path, str) or not path.strip():
            raise ConfigError("cache.path must be a non-empty string")
        return cls(path=Path(path))


@dataclass(frozen=True, slots=True)
class RunConfig:
    run: RunSettings
    model: ModelConfig
    benchmark: BenchmarkConfig
    generation: GenerationConfig
    execution: ExecutionConfig
    cache: CacheConfig

    @classmethod
    def parse(cls, data: Any) -> RunConfig:
        payload = _mapping(data, "configuration")
        _unknown(set(payload), _TOP_LEVEL_KEYS, "configuration")
        for required in ("run", "model", "benchmark"):
            if required not in payload:
                raise ConfigError(f"missing required section: {required}")
        return cls(
            run=RunSettings.parse(payload["run"]),
            model=ModelConfig.parse(payload["model"]),
            benchmark=BenchmarkConfig.parse(payload["benchmark"]),
            generation=GenerationConfig.parse(payload.get("generation", {})),
            execution=ExecutionConfig.parse(payload.get("execution", {})),
            cache=CacheConfig.parse(payload.get("cache", {})),
        )

    @property
    def fingerprint_payload(self) -> dict[str, Any]:
        """Everything that affects the produced scores.

        Excluded on purpose: the run label, the working directory, the cache
        location and the concurrency. Changing those must not invalidate a
        resume, while changing a temperature or a limit must.
        """
        return {
            "model": {
                "type": self.model.type,
                "name": self.model.name,
                "params": self.model.params,
            },
            "benchmark": {"name": self.benchmark.name, "params": self.benchmark.params},
            "generation": {
                "temperature": self.generation.temperature,
                "max_tokens": self.generation.max_tokens,
                "seed": self.generation.seed,
                "stop": list(self.generation.stop),
            },
        }

    @property
    def fingerprint(self) -> str:
        return sha256_text(canonical_json(self.fingerprint_payload))

    def as_dict(self) -> dict[str, Any]:
        return {
            "run": {"label": self.run.label, "workdir": str(self.run.workdir)},
            "model": {
                "type": self.model.type,
                "name": self.model.name,
                "label": self.model.label,
                "params": dict(self.model.params),
            },
            "benchmark": {
                "name": self.benchmark.name,
                "limit": self.benchmark.limit,
                "params": dict(self.benchmark.params),
            },
            "generation": {
                "temperature": self.generation.temperature,
                "max_tokens": self.generation.max_tokens,
                "seed": self.generation.seed,
                "stop": list(self.generation.stop),
            },
            "execution": {
                "concurrency": self.execution.concurrency,
                "requests_per_second": self.execution.requests_per_second,
                "timeout_s": self.execution.timeout_s,
                "max_attempts": self.execution.max_attempts,
                "backoff_base_s": self.execution.backoff_base_s,
                "backoff_max_s": self.execution.backoff_max_s,
            },
            "cache": {"path": str(self.cache.path)},
        }


def load_config(path: Path) -> RunConfig:
    """Read and validate a YAML configuration file."""
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"cannot read configuration {path}: {exc}") from exc
    try:
        data = yaml.safe_load(raw)
    except yaml.YAMLError as exc:
        raise ConfigError(f"invalid YAML in {path}: {exc}") from exc
    if data is None:
        raise ConfigError(f"configuration {path} is empty")
    return RunConfig.parse(data)

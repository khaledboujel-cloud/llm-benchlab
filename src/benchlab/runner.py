"""The evaluation runner.

The runner is the only place that knows about concurrency, retries, caching and
storage. Models only translate a request into a response, benchmarks only
prompt and score, and both stay testable in isolation.
"""

from __future__ import annotations

import asyncio
import json
import random
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from benchlab import __version__
from benchlab.benchmarks import build_benchmark
from benchlab.cache import ResponseCache, cache_key
from benchlab.config import RunConfig
from benchlab.errors import ConfigError, ModelError
from benchlab.metrics import percentile
from benchlab.models import GenerationRequest, Model, ModelResponse, build_model
from benchlab.rate_limit import RateLimiter
from benchlab.stats import bootstrap_mean
from benchlab.storage import ResultRecord, RunRecord, RunStore
from benchlab.utils import get_git_state, new_run_id, utc_now_iso

ProgressCallback = Callable[[int, int], None]


class _CallFailed(ModelError):
    """The final failure of a call, carrying how many attempts were made."""

    def __init__(self, error: ModelError, attempts: int) -> None:
        super().__init__(
            str(error),
            retryable=error.retryable,
            retry_after_s=error.retry_after_s,
            status=error.status,
        )
        self.attempts = attempts


@dataclass(frozen=True, slots=True)
class RunOutcome:
    run_id: str
    status: str
    total: int
    scored: int
    errors: int
    cache_hits: int
    duration_s: float
    summary: dict[str, Any]
    run_dir: Path


def _request_for(config: RunConfig, messages: tuple[Any, ...]) -> GenerationRequest:
    return GenerationRequest(
        messages=messages,
        temperature=config.generation.temperature,
        max_tokens=config.generation.max_tokens,
        seed=config.generation.seed,
        stop=config.generation.stop,
    )


async def _call_with_retries(
    model: Model,
    request: GenerationRequest,
    config: RunConfig,
    limiter: RateLimiter | None,
) -> tuple[ModelResponse, int]:
    """Call the model, honouring the retry policy and the per-call timeout."""
    last_error: ModelError | None = None
    for attempt in range(1, config.execution.max_attempts + 1):
        if limiter is not None:
            await limiter.acquire()
        try:
            async with asyncio.timeout(config.execution.timeout_s):
                response = await model.generate(request)
            return response, attempt
        except TimeoutError:
            last_error = ModelError(
                f"request timed out after {config.execution.timeout_s:g}s",
                retryable=True,
            )
        except ModelError as exc:
            last_error = exc
        except Exception as exc:
            last_error = ModelError(f"{type(exc).__name__}: {exc}", retryable=False)
        if last_error is None or not last_error.retryable:
            break
        if attempt == config.execution.max_attempts:
            break
        cap = min(
            config.execution.backoff_max_s,
            config.execution.backoff_base_s * (2 ** (attempt - 1)),
        )
        delay = random.uniform(0, cap)
        if last_error.retry_after_s is not None:
            delay = max(delay, min(last_error.retry_after_s, 300.0))
        if delay:
            await asyncio.sleep(delay)
    assert last_error is not None
    raise _CallFailed(last_error, attempt)


def _summarise(
    results: list[ResultRecord],
    *,
    duration_s: float,
    benchmark_metadata: dict[str, str],
) -> dict[str, Any]:
    scored = [result for result in results if result.ok and result.score is not None]
    errors = [result for result in results if not result.ok]
    scores = [float(result.score) for result in scored if result.score is not None]
    uncached = [result for result in scored if not result.cached]
    latencies = [result.latency_ms for result in uncached]
    cost = sum(result.cost_usd or 0.0 for result in uncached)
    saved = sum(result.cost_usd or 0.0 for result in scored if result.cached)
    summary: dict[str, Any] = {
        "n_items": len(results),
        "n_scored": len(scored),
        "n_errors": len(errors),
        "metric": benchmark_metadata.get("metric", "score"),
        "cache_hits": sum(1 for result in results if result.cached),
        "total_cost_usd": round(cost, 8),
        "cached_savings_usd": round(saved, 8),
        "latency_p50_ms": percentile(latencies, 0.5) if latencies else None,
        "latency_p95_ms": percentile(latencies, 0.95) if latencies else None,
        "duration_s": round(duration_s, 3),
        "benchmark": benchmark_metadata,
        "prompt_tokens": sum(result.prompt_tokens or 0 for result in uncached),
        "completion_tokens": sum(result.completion_tokens or 0 for result in uncached),
    }
    if scores:
        interval = bootstrap_mean(scores, seed=0)
        summary.update(
            {
                "mean_score": interval.estimate,
                "ci_low": interval.low,
                "ci_high": interval.high,
                "ci_level": interval.level,
                "ci_resamples": interval.resamples,
            }
        )
    else:
        summary.update({"mean_score": None, "ci_low": None, "ci_high": None})
    return summary


async def run_evaluation(
    config: RunConfig,
    *,
    resume: str | None = None,
    limit: int | None = None,
    progress: ProgressCallback | None = None,
) -> RunOutcome:
    benchmark = build_benchmark(config.benchmark)
    model = build_model(config.model)
    store = RunStore(config.run.workdir)
    cache = ResponseCache(config.cache.path)
    started = time.perf_counter()
    run: RunRecord | None = None

    try:
        items = benchmark.items(limit if limit is not None else config.benchmark.limit)
        if not items:
            raise ConfigError("the benchmark produced no items")
        ids = [item.id for item in items]
        if len(set(ids)) != len(ids):
            raise ConfigError("the benchmark produced duplicate item ids")

        if resume is not None:
            run = store.get_run(resume)
            if run is None:
                raise ConfigError(f"unknown run {resume!r} in {store.path}")
            if run.config_sha256 != config.fingerprint:
                raise ConfigError(
                    "refusing to resume: model, generation or benchmark parameters changed"
                )
            if run.benchmark_version != benchmark.version:
                raise ConfigError(
                    f"refusing to resume: benchmark version {benchmark.version!r} "
                    f"does not match the run's {run.benchmark_version!r}"
                )
            if run.model_fingerprint != model.fingerprint:
                raise ConfigError("refusing to resume: the model fingerprint changed")
            if run.item_count != len(items):
                raise ConfigError(
                    "refusing to resume: the item set changed "
                    f"({len(items)} items now, {run.item_count} at creation)"
                )
            run_id = run.run_id
            done = store.completed_item_ids(run_id)
            pending = [item for item in items if item.id not in done]
            run_dir = store.workdir / run_id
            raw_path = run_dir / "raw.jsonl"
        else:
            run_id = new_run_id()
            run_dir = store.workdir / run_id
            run_dir.mkdir(parents=True, exist_ok=False)
            raw_path = run_dir / "raw.jsonl"
            raw_path.touch()
            commit, dirty = get_git_state()
            run = store.create_run(
                run_id,
                label=config.run.label,
                benchmark=benchmark.name,
                benchmark_version=benchmark.version,
                model=model.display_name,
                model_fingerprint=model.fingerprint,
                config_sha256=config.fingerprint,
                config=config.as_dict(),
                item_count=len(items),
                code_version=__version__,
                git_commit=commit,
                git_dirty=dirty,
            )
            (run_dir / "run.json").write_text(
                json.dumps(
                    {
                        "run_id": run_id,
                        "created_at": run.created_at,
                        "code_version": __version__,
                        "git_commit": commit,
                        "git_dirty": dirty,
                        "config_sha256": config.fingerprint,
                        "config": config.as_dict(),
                        "benchmark": benchmark.metadata(),
                    },
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            pending = items

        limiter = (
            RateLimiter(config.execution.requests_per_second)
            if config.execution.requests_per_second
            else None
        )
        semaphore = asyncio.Semaphore(config.execution.concurrency)
        total = len(items)
        completed_count = total - len(pending)
        counter = [0]

        async def evaluate(item: Any) -> None:
            async with semaphore:
                messages = benchmark.build_messages(item)
                request = _request_for(config, messages)
                key = cache_key(model.fingerprint, request)
                cached_response = cache.get(key)
                attempts = 0
                item_started = time.perf_counter()
                response: ModelResponse | None = None
                error_text: str | None = None
                if cached_response is not None:
                    response = cached_response
                else:
                    try:
                        response, attempts = await _call_with_retries(
                            model, request, config, limiter
                        )
                        cache.put(key, model.fingerprint, request, response)
                    except _CallFailed as exc:
                        error_text = str(exc)
                        attempts = exc.attempts
                    except Exception as exc:
                        error_text = f"{type(exc).__name__}: {exc}"
                        attempts = 1
                item_latency_ms = (time.perf_counter() - item_started) * 1000
                created_at = utc_now_iso()

                score = None
                if response is not None:
                    try:
                        score = benchmark.score(item, response.text)
                    except Exception as exc:
                        error_text = f"scoring failed: {type(exc).__name__}: {exc}"

                if response is not None and score is not None:
                    record = ResultRecord(
                        item_id=item.id,
                        status="ok",
                        response_text=response.text,
                        prediction=score.prediction,
                        score=score.score,
                        correct=score.correct,
                        detail=dict(score.detail),
                        error=None,
                        latency_ms=response.latency_ms,
                        prompt_tokens=response.usage.prompt_tokens,
                        completion_tokens=response.usage.completion_tokens,
                        cost_usd=response.usage.cost_usd,
                        cached=response.cached,
                        attempts=attempts,
                        created_at=created_at,
                    )
                    raw = {
                        "item_id": item.id,
                        "status": "ok",
                        "request": request.cache_payload(),
                        "response": {
                            "text": response.text,
                            "model": response.model,
                            "finish_reason": response.finish_reason,
                            "latency_ms": response.latency_ms,
                            "usage": {
                                "prompt_tokens": response.usage.prompt_tokens,
                                "completion_tokens": response.usage.completion_tokens,
                                "cost_usd": response.usage.cost_usd,
                            },
                        },
                        "score": {
                            "correct": score.correct,
                            "score": score.score,
                            "prediction": score.prediction,
                            "detail": dict(score.detail),
                        },
                        "cached": response.cached,
                        "attempts": attempts,
                        "created_at": created_at,
                    }
                else:
                    record = ResultRecord(
                        item_id=item.id,
                        status="error",
                        response_text=response.text if response is not None else None,
                        prediction=None,
                        score=None,
                        correct=None,
                        detail={},
                        error=error_text or "unknown error",
                        latency_ms=item_latency_ms,
                        prompt_tokens=None,
                        completion_tokens=None,
                        cost_usd=None,
                        cached=False,
                        attempts=attempts,
                        created_at=created_at,
                    )
                    raw = {
                        "item_id": item.id,
                        "status": "error",
                        "request": request.cache_payload(),
                        "response": (
                            {"text": response.text, "model": response.model}
                            if response is not None
                            else None
                        ),
                        "error": record.error,
                        "attempts": attempts,
                        "created_at": created_at,
                    }
                store.add_result(run_id, record)
                with raw_path.open("a", encoding="utf-8", newline="\n") as handle:
                    handle.write(json.dumps(raw, ensure_ascii=False) + "\n")
                counter[0] += 1
                if progress is not None:
                    progress(completed_count + counter[0], total)

        await asyncio.gather(*(evaluate(item) for item in pending))

        results = store.results(run_id)
        summary = _summarise(
            results,
            duration_s=time.perf_counter() - started,
            benchmark_metadata=benchmark.metadata(),
        )
        status = "completed" if summary["n_errors"] == 0 else "completed_with_errors"
        store.finish_run(run_id, status, summary)
        return RunOutcome(
            run_id=run_id,
            status=status,
            total=total,
            scored=summary["n_scored"],
            errors=summary["n_errors"],
            cache_hits=summary["cache_hits"],
            duration_s=summary["duration_s"],
            summary=summary,
            run_dir=run_dir,
        )
    except Exception:
        if run is not None:
            store.finish_run(
                run.run_id,
                "failed",
                {"error": "run aborted; see the CLI output for the cause"},
            )
        raise
    finally:
        cache.close()
        store.close()
        await model.aclose()

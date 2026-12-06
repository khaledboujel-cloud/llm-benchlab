"""Markdown reports.

A report always shows the interval next to the point estimate. Comparisons are
paired on item id, because the same questions were answered by both models and
that pairing is what makes a small difference detectable.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from benchlab.errors import ConfigError
from benchlab.metrics import percentile
from benchlab.stats import Interval, PairedResult, bootstrap_mean, paired_bootstrap
from benchlab.storage import ResultRecord, RunRecord


def _interval_line(interval: Interval, metric: str) -> str:
    return (
        f"**{metric.capitalize()}: {interval.estimate:.4f}** "
        f"({interval.level * 100:.0f}% CI {interval.low:.4f}-{interval.high:.4f}, "
        f"n={interval.n})"
    )


def _scored(results: Sequence[ResultRecord]) -> list[ResultRecord]:
    return [result for result in results if result.ok and result.score is not None]


def render_run_report(
    run: RunRecord,
    results: Sequence[ResultRecord],
    *,
    resamples: int = 2000,
    raw_path: Path | None = None,
) -> str:
    scored = _scored(results)
    errors = [result for result in results if not result.ok]
    metadata = (run.summary or {}).get("benchmark", {})
    metric = metadata.get("metric", "score")
    lines = [
        f"# Evaluation report: {run.label}",
        "",
        "| Field | Value |",
        "| --- | --- |",
        f"| Run | `{run.run_id}` |",
        f"| Model | {run.model} |",
        f"| Benchmark | {run.benchmark} `{run.benchmark_version}` |",
        f"| Created | {run.created_at} |",
        f"| Status | {run.status} |",
        f"| Items | {len(results)} |",
        "",
        "## Result",
        "",
    ]
    if scored:
        scores = [float(result.score) for result in scored if result.score is not None]
        interval = bootstrap_mean(scores, resamples=resamples)
        lines.append(_interval_line(interval, metric))
        lines.append("")
        lines.append(f"Errors: {len(errors)} | Cache hits: {sum(r.cached for r in results)}")
    else:
        lines.append("No item was scored successfully; this run has no result.")
    lines.append("")

    uncached = [result for result in scored if not result.cached]
    latencies = [result.latency_ms for result in uncached]
    cost = sum(result.cost_usd or 0.0 for result in uncached)
    saved = sum(result.cost_usd or 0.0 for result in scored if result.cached)
    if latencies:
        latency_line = (
            f"- Latency: p50 {percentile(latencies, 0.5):.1f} ms, "
            f"p95 {percentile(latencies, 0.95):.1f} ms"
        )
    else:
        latency_line = "- Latency: n/a (all responses were cached)"
    lines.extend(
        [
            "## Cost and latency",
            "",
            f"- Cost: **${cost:.6f}** (cached responses saved ${saved:.6f})",
            latency_line,
            f"- Tokens (uncached): {sum(r.prompt_tokens or 0 for r in uncached):,} prompt, "
            f"{sum(r.completion_tokens or 0 for r in uncached):,} completion",
            "",
        ]
    )

    if errors:
        lines.extend(["## Errors", ""])
        for result in errors[:5]:
            lines.append(f"- `{result.item_id}`: {result.error}")
        if len(errors) > 5:
            lines.append(f"- ... and {len(errors) - 5} more")
        lines.append("")

    if metadata:
        lines.extend(["## Benchmark", ""])
        lines.append(f"- Description: {metadata.get('description', 'unknown')}")
        lines.append(f"- Metric: {metadata.get('metric', 'unknown')}")
        lines.append(f"- Licence: {metadata.get('license', 'unknown')}")
        lines.append(f"- Source: {metadata.get('source', 'unknown')}")
        lines.append("")

    lines.extend(
        [
            "## Reproducibility",
            "",
            f"- Configuration SHA-256: `{run.config_sha256}`",
            f"- Code version: {run.code_version}",
            f"- Git commit: `{run.git_commit or 'unknown'}`"
            f"{' (dirty tree)' if run.git_dirty else ''}",
            f"- Raw responses: `{raw_path.as_posix()}`"
            if raw_path
            else "- Raw responses: not found",
            "",
        ]
    )
    return "\n".join(lines)


def render_comparison(
    run_a: RunRecord,
    results_a: Sequence[ResultRecord],
    run_b: RunRecord,
    results_b: Sequence[ResultRecord],
    *,
    resamples: int = 2000,
) -> str:
    """Paired comparison of two runs of the same benchmark."""
    if (run_a.benchmark, run_a.benchmark_version) != (run_b.benchmark, run_b.benchmark_version):
        raise ConfigError(
            "cannot compare runs from different benchmarks or versions: "
            f"{run_a.benchmark} {run_a.benchmark_version} vs "
            f"{run_b.benchmark} {run_b.benchmark_version}"
        )
    by_a = {result.item_id: result for result in _scored(results_a)}
    by_b = {result.item_id: result for result in _scored(results_b)}
    shared = sorted(set(by_a) & set(by_b))
    if not shared:
        raise ConfigError("the two runs have no scored items in common")
    scores_a = [float(by_a[item_id].score) for item_id in shared]  # type: ignore[arg-type]
    scores_b = [float(by_b[item_id].score) for item_id in shared]  # type: ignore[arg-type]
    interval_a = bootstrap_mean(scores_a, resamples=resamples)
    interval_b = bootstrap_mean(scores_b, resamples=resamples)
    paired: PairedResult = paired_bootstrap(scores_a, scores_b, resamples=resamples)
    metric = ((run_a.summary or {}).get("benchmark") or {}).get("metric", "score")
    lines = [
        f"# Comparison: {run_a.model} vs {run_b.model}",
        "",
        f"Benchmark **{run_a.benchmark}** `{run_a.benchmark_version}`, "
        f"{len(shared)} items scored by both models.",
        "",
        "| Model | Run | " + metric.capitalize() + " (95% CI) |",
        "| --- | --- | --- |",
        f"| {run_a.model} | `{run_a.run_id}` | "
        f"{interval_a.estimate:.4f} ({interval_a.low:.4f}-{interval_a.high:.4f}) |",
        f"| {run_b.model} | `{run_b.run_id}` | "
        f"{interval_b.estimate:.4f} ({interval_b.low:.4f}-{interval_b.high:.4f}) |",
        "",
        "## Paired difference (A - B)",
        "",
        f"**{paired.estimate:+.4f}** "
        f"(95% CI {paired.low:+.4f} to {paired.high:+.4f}, "
        f"p={paired.p_value:.4f}, n={paired.n})",
        "",
        f"Item outcomes: {paired.wins} wins, {paired.ties} ties, {paired.losses} losses.",
        "",
        "A p-value above 0.05 does not prove the models are equal; it means this "
        "sample does not show a difference large enough to separate them.",
        "",
    ]
    return "\n".join(lines)

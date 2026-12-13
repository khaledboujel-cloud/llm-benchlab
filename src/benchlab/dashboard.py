"""A local dashboard for the runs already in a workspace.

Standard library only, on purpose: the dashboard has to start on the machine
that produced the runs, without a front-end toolchain, a Node install or a
second package to keep in sync. Pages are rendered on the server and contain
no JavaScript at all, so a model response that happens to contain markup can
never turn into code in the browser.

Every number shown here comes from the SQLite index written by
:mod:`benchlab.runner`; nothing is recomputed differently from
:mod:`benchlab.report`.
"""

from __future__ import annotations

import contextlib
import html
import json
import webbrowser
from collections.abc import Sequence
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote, unquote, urlparse

from benchlab import __version__
from benchlab.report import render_run_report
from benchlab.storage import ResultRecord, RunRecord, RunStore

MAX_CHART_ROWS = 10
MAX_RESPONSE_CHARS = 4000

# No script is ever allowed to run; connect-src stays on 'self' so the JSON
# endpoints remain usable from the page's own origin and from devtools.
_CSP = (
    "default-src 'none'; script-src 'none'; style-src 'unsafe-inline'; "
    "img-src data:; connect-src 'self'; base-uri 'none'; form-action 'none'"
)

_STYLE = """
:root {
  color-scheme: light dark;
  --ink: #16202b; --muted: #5b6b7a; --line: #d6dee6; --paper: #f6f8fa;
  --card: #ffffff; --accent: #1f6feb; --good: #1a7f37; --bad: #b3261e;
  --warn: #9a6700; --whisker: #8b98a5;
}
@media (prefers-color-scheme: dark) {
  :root { --ink: #e6edf3; --muted: #9aa8b6; --line: #2b3947; --paper: #0d1117;
          --card: #131a22; --accent: #58a6ff; --good: #3fb950; --bad: #ff7b72;
          --warn: #d29922; --whisker: #7d8996; }
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--paper); color: var(--ink);
       font: 15px/1.5 ui-sans-serif, system-ui, "Segoe UI", Helvetica, Arial, sans-serif; }
main { max-width: 1060px; margin: 0 auto; padding: 24px 20px 64px; }
header.top { max-width: 1060px; margin: 0 auto; padding: 20px 20px 0; display: flex;
             align-items: baseline; gap: 12px; flex-wrap: wrap; }
.brand { font-weight: 650; letter-spacing: -0.01em; font-size: 18px; }
.sub { color: var(--muted); font-size: 13px; }
code, .mono { font-family: ui-monospace, "Cascadia Mono", Consolas, monospace; font-size: 12.5px;
             overflow-wrap: anywhere; }
.card { background: var(--card); border: 1px solid var(--line); border-radius: 10px;
        padding: 18px 20px; margin: 0 0 18px; }
h1 { font-size: 20px; margin: 0 0 2px; }
h2 { font-size: 15px; text-transform: uppercase; letter-spacing: 0.06em;
     color: var(--muted); margin: 0 0 12px; font-weight: 600; }
h3 { font-size: 14px; margin: 20px 0 8px; }
p { margin: 0 0 10px; }
a { color: var(--accent); text-decoration: none; }
a:hover { text-decoration: underline; }
.table-wrap { overflow-x: auto; margin: 0 -4px; padding: 0 4px; }
table { width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; }
th, td { text-align: left; padding: 7px 10px; border-bottom: 1px solid var(--line);
         vertical-align: top; }
th { font-size: 12px; text-transform: uppercase; letter-spacing: 0.05em;
     color: var(--muted); font-weight: 600; }
tr:last-child td { border-bottom: none; }
td.num, th.num { text-align: right; }
.warn { border-left: 3px solid var(--warn); padding: 10px 14px; border-radius: 6px;
        background: color-mix(in srgb, var(--warn) 8%, transparent);
        margin: 0 0 18px; font-size: 14px; }
.good { color: var(--good); } .bad { color: var(--bad); } .muted { color: var(--muted); }
.statgrid { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
            gap: 12px; margin: 4px 0 16px; }
.stat { border: 1px solid var(--line); border-radius: 8px; padding: 10px 12px; }
.stat .k { font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em;
           color: var(--muted); }
.stat .v { font-size: 19px; font-weight: 600; font-variant-numeric: tabular-nums; }
.stat .d { font-size: 12px; color: var(--muted); }
.chart { overflow-x: auto; margin: 8px 0 4px; }
.chart svg { display: block; max-width: 100%; height: auto; }
.filter { display: flex; gap: 14px; font-size: 13px; margin: 0 0 10px; }
.filter a.active { font-weight: 650; text-decoration: none; color: var(--ink); }
details summary { cursor: pointer; color: var(--accent); font-size: 13px; }
pre { white-space: pre-wrap; word-break: break-word; background: var(--paper);
      border: 1px solid var(--line); border-radius: 6px; padding: 10px; margin: 8px 0 0;
      font-size: 12.5px; max-height: 320px; overflow: auto; }
footer { max-width: 1060px; margin: 0 auto; padding: 0 20px 40px;
         color: var(--muted); font-size: 12.5px; }
.nav { display: flex; gap: 16px; flex-wrap: wrap; font-size: 13px; margin: 0 0 14px; }
""".strip()


# -- data ------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RunView:
    """One run, flattened to what the page needs."""

    run: RunRecord
    metric: str
    mean: float | None
    low: float | None
    high: float | None
    n_scored: int
    n_errors: int
    cost_usd: float
    latency_p50: float | None
    latency_p95: float | None
    cache_hits: int
    mock: bool

    @property
    def label(self) -> str:
        return self.run.label or self.run.model

    @property
    def model_label(self) -> str:
        return self.run.model

    @property
    def has_interval(self) -> bool:
        return self.mean is not None and self.low is not None and self.high is not None


def _float(value: object) -> float | None:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _int(value: object) -> int:
    return int(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else 0


def view_run(run: RunRecord) -> RunView:
    summary: dict[str, Any] = run.summary or {}
    metadata = summary.get("benchmark") or {}
    model_config = (run.config or {}).get("model") or {}
    return RunView(
        run=run,
        metric=str(summary.get("metric") or metadata.get("metric") or "score"),
        mean=_float(summary.get("mean_score")),
        low=_float(summary.get("ci_low")),
        high=_float(summary.get("ci_high")),
        n_scored=_int(summary.get("n_scored")),
        n_errors=_int(summary.get("n_errors")),
        cost_usd=_float(summary.get("total_cost_usd")) or 0.0,
        latency_p50=_float(summary.get("latency_p50_ms")),
        latency_p95=_float(summary.get("latency_p95_ms")),
        cache_hits=_int(summary.get("cache_hits")),
        mock=model_config.get("type") == "mock",
    )


def _score_text(view: RunView) -> str:
    if view.mean is None:
        return "no score"
    return f"{view.mean:.4f}"


def _interval_text(view: RunView) -> str:
    if not view.has_interval:
        return ""
    assert view.low is not None and view.high is not None
    return f"95% CI {view.low:.4f}-{view.high:.4f}"


def _or_dash(value: float | None, digits: int = 1, suffix: str = "") -> str:
    return "—" if value is None else f"{value:.{digits}f}{suffix}"


# -- svg -------------------------------------------------------------------


def _nice_top(value: float) -> float:
    """Round the axis top up so the tallest interval is not glued to the edge."""
    if value <= 0:
        return 1.0
    if value <= 1.0:
        return 1.0
    step = 10 ** (len(str(int(value))) - 1)
    return float(int(value / step + 1) * step)


def _chart_labels(rows: Sequence[RunView]) -> list[str]:
    """Run labels, disambiguated with the run id when two runs share one."""
    counts: dict[str, int] = {}
    for view in rows:
        counts[view.label] = counts.get(view.label, 0) + 1
    return [
        f"{view.label} · {view.run.run_id[-6:]}" if counts[view.label] > 1 else view.label
        for view in rows
    ]


def render_score_chart(views: Sequence[RunView], *, metric: str = "score") -> str:
    """Bars with their bootstrap interval, so no point stands alone."""
    rows = [view for view in views if view.mean is not None]
    rows = sorted(rows, key=lambda view: view.mean or 0.0, reverse=True)[:MAX_CHART_ROWS]
    if not rows:
        return '<p class="muted">No run in this workspace has a score yet.</p>'
    labels = _chart_labels(rows)

    width, height = 780, 260
    left, right, top, bottom = 52, 16, 18, 58
    plot_w, plot_h = width - left - right, height - top - bottom
    axis_top = _nice_top(
        max((view.high if view.high is not None else view.mean) or 0 for view in rows)
    )
    baseline = top + plot_h
    slot = plot_w / len(rows)
    bar_w = min(58.0, slot * 0.55)

    parts = [
        f'<svg viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="Bar chart of {html.escape(metric)} per run with 95% intervals" '
        f'xmlns="http://www.w3.org/2000/svg">',
        '<g font-family="ui-sans-serif, system-ui, sans-serif" font-size="11">',
    ]
    for index in range(5):
        value = axis_top * index / 4
        y = baseline - plot_h * index / 4
        parts.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{width - right}" y2="{y:.1f}" '
            f'stroke="var(--line)" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{left - 8}" y="{y + 4:.1f}" text-anchor="end" fill="var(--muted)">'
            f"{value:.2f}</text>"
        )

    for index, view in enumerate(rows):
        mean = view.mean or 0.0
        centre = left + slot * (index + 0.5)
        bar_h = plot_h * (mean / axis_top)
        label = labels[index]
        label = label if len(label) <= 20 else label[:19] + "…"
        parts.append(
            f'<rect x="{centre - bar_w / 2:.1f}" y="{baseline - bar_h:.1f}" width="{bar_w:.1f}" '
            f'height="{max(bar_h, 1.0):.1f}" rx="3" fill="var(--accent)" opacity="0.28">'
            f"<title>{html.escape(view.model_label)} · {html.escape(view.label)}: "
            f"{mean:.4f} {html.escape(metric)}</title></rect>"
        )
        if view.has_interval:
            assert view.low is not None and view.high is not None
            low_y = baseline - plot_h * (max(view.low, 0.0) / axis_top)
            high_y = baseline - plot_h * (min(view.high, axis_top) / axis_top)
            cap = 5.0
            parts.append(
                f'<line x1="{centre:.1f}" y1="{high_y:.1f}" x2="{centre:.1f}" y2="{low_y:.1f}" '
                f'stroke="var(--whisker)" stroke-width="1.6"/>'
                f'<line x1="{centre - cap:.1f}" y1="{high_y:.1f}" x2="{centre + cap:.1f}" '
                f'y2="{high_y:.1f}" stroke="var(--whisker)" stroke-width="1.6"/>'
                f'<line x1="{centre - cap:.1f}" y1="{low_y:.1f}" x2="{centre + cap:.1f}" '
                f'y2="{low_y:.1f}" stroke="var(--whisker)" stroke-width="1.6"/>'
            )
        parts.append(
            f'<text x="{centre:.1f}" y="{baseline - bar_h - 8:.1f}" text-anchor="middle" '
            f'fill="var(--ink)" font-weight="600">{mean:.3f}</text>'
        )
        parts.append(
            f'<text x="{centre:.1f}" y="{baseline + 18}" text-anchor="middle" fill="var(--muted)">'
            f"{html.escape(label)}</text>"
        )
    parts.append(
        f'<line x1="{left}" y1="{baseline}" x2="{width - right}" y2="{baseline}" '
        f'stroke="var(--muted)" stroke-width="1"/>'
    )
    parts.append(
        f'<text x="{left}" y="{height - 8}" fill="var(--muted)">bar = mean {html.escape(metric)}, '
        f"whisker = 95% bootstrap interval over items</text>"
    )
    parts.append("</g></svg>")
    return "".join(parts)


def render_cost_chart(views: Sequence[RunView], *, metric: str = "score") -> str:
    """Score against cost, only when the workspace actually has prices."""
    rows = [view for view in views if view.mean is not None and view.cost_usd > 0]
    if len(rows) < 2:
        return (
            '<p class="muted">No cost-performance curve: this workspace has no two runs with '
            "both a score and a price. The mock adapter reports $0, and a curve needs at least "
            "two priced runs.</p>"
        )

    width, height = 780, 260
    left, right, top, bottom = 62, 20, 18, 58
    plot_w, plot_h = width - left - right, height - top - bottom
    max_cost = max(view.cost_usd for view in rows)
    axis_top = _nice_top(
        max(view.high if view.high is not None else view.mean or 0 for view in rows)
    )

    def px(cost: float) -> float:
        return left + plot_w * (cost / max_cost if max_cost else 0.0)

    def py(score: float) -> float:
        return top + plot_h - plot_h * (score / axis_top)

    parts = [
        f'<svg viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="Scatter of {html.escape(metric)} against cost in USD" '
        f'xmlns="http://www.w3.org/2000/svg">',
        '<g font-family="ui-sans-serif, system-ui, sans-serif" font-size="11">',
    ]
    for index in range(5):
        value = axis_top * index / 4
        y = py(value)
        parts.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{width - right}" y2="{y:.1f}" '
            f'stroke="var(--line)"/>'
            f'<text x="{left - 8}" y="{y + 4:.1f}" text-anchor="end" fill="var(--muted)">'
            f"{value:.2f}</text>"
        )
    parts.append(
        f'<line x1="{left}" y1="{top + plot_h}" x2="{width - right}" y2="{top + plot_h}" '
        f'stroke="var(--muted)"/>'
    )
    for fraction in (0.0, 0.5, 1.0):
        cost = max_cost * fraction
        parts.append(
            f'<text x="{px(cost):.1f}" y="{top + plot_h + 18}" text-anchor="middle" '
            f'fill="var(--muted)">${cost:.4f}</text>'
        )
    labels = _chart_labels(rows)
    for view, label in zip(rows, labels, strict=True):
        assert view.mean is not None
        x, y = px(view.cost_usd), py(view.mean)
        parts.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="var(--accent)">'
            f"<title>{html.escape(view.model_label)} · {html.escape(view.label)}: "
            f"${view.cost_usd:.6f}, {view.mean:.4f}</title></circle>"
            f'<text x="{x + 9:.1f}" y="{y + 4:.1f}" fill="var(--ink)">'
            f"{html.escape(label[:24])}</text>"
        )
    parts.append(
        f'<text x="{left}" y="{height - 8}" fill="var(--muted)">cost = total USD charged for '
        f"uncached responses</text>"
    )
    parts.append("</g></svg>")
    return "".join(parts)


# -- page ------------------------------------------------------------------


def _cell(value: str) -> str:
    return html.escape(value)


def _run_href(run_id: str, *, show: str | None = None) -> str:
    href = f"/run/{quote(run_id)}"
    return f"{href}?show={show}" if show else href


def _link(href: str, text: str, *, standalone: bool) -> str:
    if standalone:
        return _cell(text)
    return f'<a href="{html.escape(href, quote=True)}">{_cell(text)}</a>'


def _ranking_table(views: Sequence[RunView], *, selected_id: str | None, standalone: bool) -> str:
    # Best score first; among equal scores the newest run wins. The second sort
    # is stable, so it only breaks ties left by the first one.
    rows = sorted(views, key=lambda view: view.run.created_at, reverse=True)
    rows.sort(key=lambda view: (view.mean is None, -(view.mean or 0.0)))
    if not rows:
        return (
            '<p class="muted">No runs yet. Produce one with '
            "<code>benchlab run configs/smoke-mock.yaml</code>, then reload this page.</p>"
        )
    header = (
        '<tr><th>Model</th><th>Benchmark</th><th class="num">Score (95% CI)</th>'
        '<th class="num">Items</th><th class="num">Errors</th>'
        '<th class="num">Cost</th><th class="num">p50</th><th>Run</th></tr>'
    )
    body: list[str] = []
    for view in rows:
        run = view.run
        score = _cell(_score_text(view))
        interval = _cell(_interval_text(view))
        name = _link(_run_href(run.run_id), view.model_label, standalone=standalone)
        if run.run_id == selected_id:
            name = f"<strong>{name}</strong>"
        if view.label != view.model_label:
            name += f'<div class="muted">{_cell(view.label)}</div>'
        score_cell = f'{score}<span class="muted"> {interval}</span>' if interval else score
        body.append(
            "<tr>"
            f"<td>{name}</td>"
            f"<td>{_cell(run.benchmark)} "
            f'<span class="muted">{_cell(run.benchmark_version)}</span></td>'
            f'<td class="num">{score_cell}</td>'
            f'<td class="num">{view.n_scored}/{run.item_count}</td>'
            f'<td class="num">{view.n_errors}</td>'
            f'<td class="num">${view.cost_usd:.6f}</td>'
            f'<td class="num">{_or_dash(view.latency_p50)}</td>'
            f'<td class="mono">{_cell(run.run_id)}</td>'
            "</tr>"
        )
    return f'<div class="table-wrap"><table>{header}{"".join(body)}</table></div>'


def _details_table(run: RunRecord) -> str:
    config = run.config or {}
    model = config.get("model") or {}
    rows = [
        (
            "Model",
            f"{_cell(run.model)} "
            f'<span class="muted">({_cell(str(model.get("type") or "unknown"))})</span>',
        ),
        ("Benchmark", f"{_cell(run.benchmark)} <code>{_cell(run.benchmark_version)}</code>"),
        ("Status", _cell(run.status)),
        ("Created", _cell(run.created_at)),
        ("Finished", _cell(run.finished_at or "—")),
        ("Code version", _cell(run.code_version)),
        ("Git commit", f"<code>{_cell(run.git_commit or 'unknown')}</code>"),
        ("Config SHA-256", f"<code>{_cell(run.config_sha256[:16])}…</code>"),
        ("Model fingerprint", f"<code>{_cell(run.model_fingerprint[:16])}…</code>"),
    ]
    if run.git_dirty:
        rows.append(("Working tree", "dirty — the commit does not describe this build"))
    body = "".join(
        f'<tr><th style="width:180px">{_cell(key)}</th><td>{value}</td></tr>' for key, value in rows
    )
    return f'<div class="table-wrap"><table>{body}</table></div>'


def _item_rows(results: Sequence[ResultRecord], *, show: str) -> tuple[list[str], int]:
    failures = [result for result in results if result.status != "ok" or (result.correct is False)]
    selected = failures if show == "failures" else list(results)
    rows: list[str] = []
    for result in selected:
        expected = result.detail.get("expected")
        if result.status != "ok":
            outcome = '<span class="bad">error</span>'
        elif result.correct:
            outcome = '<span class="good">pass</span>'
        else:
            outcome = '<span class="bad">fail</span>'
        response = (result.response_text or "").strip()
        if len(response) > MAX_RESPONSE_CHARS:
            response = response[:MAX_RESPONSE_CHARS] + "\n… (truncated)"
        response_cell = (
            "<details><summary>response</summary>"
            f"<pre>{_cell(response or '(empty)')}</pre></details>"
        )
        rows.append(
            "<tr>"
            f'<td class="mono">{_cell(result.item_id)}</td>'
            f"<td>{outcome}</td>"
            f'<td class="num">{_or_dash(result.score, 2)}</td>'
            f'<td class="mono">{_cell(result.prediction or "—")}</td>'
            f'<td class="mono">{_cell(str(expected)) if expected is not None else "—"}</td>'
            f'<td class="num">{result.latency_ms:.0f}</td>'
            f'<td class="num">{"yes" if result.cached else ""}</td>'
            f"<td>{response_cell}</td>"
            "</tr>"
        )
    return rows, len(failures)


def _errors_block(results: Sequence[ResultRecord]) -> str:
    errors = [result for result in results if result.status != "ok"]
    if not errors:
        return ""
    items = "".join(
        f"<li><code>{_cell(result.item_id)}</code>: {_cell(result.error or 'unknown error')} "
        f'<span class="muted">({result.attempts} attempt(s))</span></li>'
        for result in errors[:10]
    )
    more = f'<li class="muted">… and {len(errors) - 10} more</li>' if len(errors) > 10 else ""
    return f"<h3>Errors</h3><ul>{items}{more}</ul>"


def render_run_section(
    view: RunView,
    results: Sequence[ResultRecord],
    *,
    show: str,
    standalone: bool,
    workdir_label: str,
) -> str:
    run = view.run
    mock_banner = (
        '<p class="warn"><strong>Mock model.</strong> These answers are configuration, not '
        "capability: the mock returns fixed text, so this score measures the harness, not a "
        "model. Quoting it as a benchmark result would be wrong.</p>"
        if view.mock
        else ""
    )
    headline = f"{view.mean:.4f}" if view.mean is not None else "n/a"
    stats = [
        ("Score", headline, _interval_text(view) or "no interval"),
        ("Items", f"{view.n_scored}/{run.item_count}", f"{view.n_errors} error(s)"),
        ("Cost", f"${view.cost_usd:.6f}", f"{view.cache_hits} cache hit(s)"),
        (
            "Latency",
            f"{_or_dash(view.latency_p50, 0)} ms",
            f"p95 {_or_dash(view.latency_p95, 0)} ms",
        ),
    ]
    stats_html = "".join(
        f'<div class="stat"><div class="k">{_cell(key)}</div><div class="v">{_cell(value)}</div>'
        f'<div class="d">{_cell(hint)}</div></div>'
        for key, value, hint in stats
    )
    rows, failure_count = _item_rows(results, show=show)
    filter_html = (
        '<div class="filter">'
        f'<a class="{"active" if show != "failures" else ""}" '
        f'href="{html.escape(_run_href(run.run_id), quote=True)}">All {len(results)}</a>'
        f'<a class="{"active" if show == "failures" else ""}" '
        f'href="{html.escape(_run_href(run.run_id, show="failures"), quote=True)}">'
        f"Failures {failure_count}</a></div>"
        if not standalone
        else ""
    )
    head = (
        '<table><tr><th>Item</th><th>Outcome</th><th class="num">Score</th>'
        '<th>Prediction</th><th>Expected</th><th class="num">ms</th>'
        '<th class="num">Cached</th><th>Response</th></tr>'
    )
    items = (
        f'<div class="table-wrap">{head}{"".join(rows)}</table></div>'
        if rows
        else '<p class="muted">No item matches this filter.</p>'
    )
    export = (
        ""
        if standalone
        else (
            '<div class="nav">'
            f'<a href="/run/{quote(run.run_id)}/report.md">Markdown report</a>'
            f'<a href="/run/{quote(run.run_id)}/report.html">Standalone HTML</a>'
            '<a href="/api/runs/' + quote(run.run_id) + '">JSON</a>'
            "</div>"
        )
    )
    tooltip = (
        ""
        if standalone
        else f'<span class="muted"> · workspace <code>{_cell(workdir_label)}</code></span>'
    )
    return (
        f"<h1>{_cell(view.label)}</h1>"
        f'<p class="sub">{_cell(run.model)} · {_cell(run.benchmark)} '
        f"<code>{_cell(run.benchmark_version)}</code> · <code>{_cell(run.run_id)}</code>"
        f"{tooltip}</p>"
        f"{mock_banner}"
        f"{export}"
        f'<div class="statgrid">{stats_html}</div>'
        f"<h3>Provenance</h3>{_details_table(run)}"
        f"{_errors_block(results)}"
        f"<h3>Items</h3>{filter_html}{items}"
    )


def render_page(
    *,
    views: Sequence[RunView],
    selected: RunView | None,
    results: Sequence[ResultRecord],
    show: str = "all",
    standalone: bool = False,
    workdir_label: str = "runs",
    notice: str = "",
) -> str:
    metric = selected.metric if selected is not None else (views[0].metric if views else "score")
    header_html = (
        '<header class="top"><span class="brand">llm-benchlab</span>'
        f'<span class="sub">v{_cell(__version__)} · {len(views)} run(s) · '
        f"metric <code>{_cell(metric)}</code></span></header>"
    )
    ranking = _ranking_table(
        views,
        selected_id=selected.run.run_id if selected else None,
        standalone=standalone,
    )
    body = [
        header_html,
        f"<main>{notice}",
        f'<section class="card"><h2>Runs</h2>{ranking}'
        f'<div class="chart">{render_score_chart(views, metric=metric)}</div>'
        f"<h3>Cost against {_cell(metric)}</h3>"
        f'<div class="chart">{render_cost_chart(views, metric=metric)}</div></section>',
    ]
    if selected is not None:
        section = render_run_section(
            selected,
            results,
            show=show,
            standalone=standalone,
            workdir_label=workdir_label,
        )
        body.append(f'<section class="card">{section}</section>')
    else:
        body.append(
            '<section class="card"><p class="muted">Pick a run above, or produce one with '
            "<code>benchlab run configs/smoke-mock.yaml</code>.</p></section>"
        )
    body.append(
        "</main><footer>Every score is a mean over items with a percentile bootstrap interval "
        f"({_cell(metric)}). Intervals that overlap mean the sample does not separate the two "
        "runs; that is not proof of equality. Source: the SQLite index in the workspace.</footer>"
    )
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>llm-benchlab — {_cell(selected.label if selected else 'runs')}</title>"
        f"<style>{_STYLE}</style></head><body>{''.join(body)}</body></html>"
    )


# -- http ------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Response:
    status: int
    content_type: str
    body: bytes
    headers: tuple[tuple[str, str], ...] = ()


def _page(status: int, body: str, *, standalone: bool = False) -> Response:
    headers = [("X-Content-Type-Options", "nosniff"), ("Cache-Control", "no-store")]
    if not standalone:
        headers.append(("Content-Security-Policy", _CSP))
    return Response(status, "text/html; charset=utf-8", body.encode("utf-8"), tuple(headers))


def _not_found(message: str) -> Response:
    return _page(
        404,
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        f"<title>llm-benchlab — not found</title><style>{_STYLE}</style></head><body>"
        f'<main><section class="card"><h1>Not found</h1><p>{_cell(message)}</p>'
        '<p><a href="/">Back to the runs</a></p></section></main></body></html>',
    )


def _api_not_found(message: str) -> Response:
    return Response(
        404,
        "application/json; charset=utf-8",
        json.dumps({"error": message}).encode("utf-8"),
        (("Cache-Control", "no-store"),),
    )


def _load(workdir: Path) -> tuple[list[RunView], RunStore]:
    store = RunStore(workdir)
    views = [view_run(run) for run in store.list_runs(limit=200)]
    return views, store


def _run_items(store: RunStore, run: RunRecord) -> list[ResultRecord]:
    return store.results(run.run_id)


def _selected(views: Sequence[RunView], run_id: str | None) -> RunView | None:
    if not views:
        return None
    if run_id is None:
        return views[0]
    for view in views:
        if view.run.run_id == run_id:
            return view
    return None


def build_response(workdir: Path, raw_path: str) -> Response:
    """Route one GET. Kept pure so the routes are testable without a socket."""
    parsed = urlparse(raw_path)
    path = parsed.path.rstrip("/") or "/"
    query = parse_qs(parsed.query)
    show = "failures" if query.get("show") == ["failures"] else "all"

    if path == "/":
        if not (workdir / "runs.sqlite3").is_file():
            return _page(
                200,
                render_page(
                    views=[],
                    selected=None,
                    results=[],
                    show=show,
                    workdir_label=str(workdir),
                    notice=(
                        '<p class="warn">No runs database in this workspace yet. Run '
                        "<code>benchlab run configs/smoke-mock.yaml</code> first, then reload."
                        "</p>"
                    ),
                ),
            )
        views, store = _load(workdir)
        with store:
            view = _selected(views, None)
            results = _run_items(store, view.run) if view else []
        return _page(
            200,
            render_page(
                views=views,
                selected=view,
                results=results,
                show=show,
                workdir_label=str(workdir),
            ),
        )

    if path == "/api/runs":
        if not (workdir / "runs.sqlite3").is_file():
            payload = {"workdir": str(workdir), "runs": []}
            return Response(
                200,
                "application/json; charset=utf-8",
                json.dumps(payload, indent=2).encode("utf-8"),
                (("Cache-Control", "no-store"),),
            )
        views, store = _load(workdir)
        store.close()
        payload = {
            "workdir": str(workdir),
            "runs": [
                {
                    "run_id": view.run.run_id,
                    "label": view.label,
                    "model": view.run.model,
                    "benchmark": view.run.benchmark,
                    "benchmark_version": view.run.benchmark_version,
                    "status": view.run.status,
                    "created_at": view.run.created_at,
                    "metric": view.metric,
                    "mean_score": view.mean,
                    "ci_low": view.low,
                    "ci_high": view.high,
                    "n_scored": view.n_scored,
                    "n_errors": view.n_errors,
                    "cost_usd": view.cost_usd,
                    "latency_p50_ms": view.latency_p50,
                    "mock": view.mock,
                }
                for view in views
            ],
        }
        return Response(
            200,
            "application/json; charset=utf-8",
            json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8"),
            (("Cache-Control", "no-store"),),
        )

    segments = [unquote(segment) for segment in path.split("/") if segment]
    if len(segments) >= 2 and segments[0] == "api" and segments[1] == "runs":
        if not (workdir / "runs.sqlite3").is_file():
            return _api_not_found("no runs in this workspace")
        if len(segments) != 3:
            return _api_not_found(f"unknown route {raw_path}")
        with RunStore(workdir) as store:
            run = store.get_run(segments[2])
            if run is None:
                return _api_not_found(f"unknown run {segments[2]}")
            results = store.results(run.run_id)
        view = view_run(run)
        payload = {
            "run": {
                "run_id": run.run_id,
                "label": view.label,
                "model": run.model,
                "model_fingerprint": run.model_fingerprint,
                "benchmark": run.benchmark,
                "benchmark_version": run.benchmark_version,
                "status": run.status,
                "created_at": run.created_at,
                "finished_at": run.finished_at,
                "code_version": run.code_version,
                "git_commit": run.git_commit,
                "git_dirty": run.git_dirty,
                "config_sha256": run.config_sha256,
                "metric": view.metric,
                "mock": view.mock,
            },
            "summary": run.summary or {},
            "items": [
                {
                    "item_id": result.item_id,
                    "status": result.status,
                    "score": result.score,
                    "correct": result.correct,
                    "prediction": result.prediction,
                    "expected": result.detail.get("expected"),
                    "error": result.error,
                    "latency_ms": result.latency_ms,
                    "cached": result.cached,
                    "attempts": result.attempts,
                    "prompt_tokens": result.prompt_tokens,
                    "completion_tokens": result.completion_tokens,
                    "cost_usd": result.cost_usd,
                    "response_text": result.response_text,
                }
                for result in results
            ],
        }
        return Response(
            200,
            "application/json; charset=utf-8",
            json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8"),
            (("Cache-Control", "no-store"),),
        )

    if len(segments) >= 2 and segments[0] == "run" and len(segments) <= 3:
        run_id = segments[1]
        action = segments[2] if len(segments) > 2 else ""
        if not (workdir / "runs.sqlite3").is_file():
            return _not_found("no runs in this workspace")
        with RunStore(workdir) as store:
            run = store.get_run(run_id)
            if run is None:
                return _not_found(f"unknown run {run_id}")
            results = store.results(run.run_id)
            views = [view_run(item) for item in store.list_runs(limit=200)]
        view = view_run(run)
        if action == "report.md":
            text = render_run_report(
                run,
                results,
                raw_path=workdir / run.run_id / "raw.jsonl"
                if (workdir / run.run_id / "raw.jsonl").is_file()
                else None,
            )
            return Response(
                200,
                "text/markdown; charset=utf-8",
                text.encode("utf-8"),
                (
                    ("Content-Disposition", f'attachment; filename="{run.run_id}-report.md"'),
                    ("Cache-Control", "no-store"),
                ),
            )
        if action == "report.html":
            page = render_page(
                views=views,
                selected=view,
                results=results,
                standalone=True,
                workdir_label=str(workdir),
            )
            return _page(200, page, standalone=True)
        if action == "":
            return _page(
                200,
                render_page(
                    views=views,
                    selected=view,
                    results=results,
                    show=show,
                    workdir_label=str(workdir),
                ),
            )
        return _not_found(f"unknown route {raw_path}")

    return _not_found(f"unknown route {raw_path}")


class _Handler(BaseHTTPRequestHandler):
    server_version = "benchlab-dashboard"
    protocol_version = "HTTP/1.1"

    def do_GET(self) -> None:
        workdir: Path = self.server.workdir  # type: ignore[attr-defined]
        try:
            response = build_response(workdir, self.path)
        except Exception as exc:
            body = (
                '<!doctype html><html lang="en"><head><meta charset="utf-8">'
                f"<title>llm-benchlab — error</title><style>{_STYLE}</style></head><body>"
                '<main><section class="card"><h1>Request failed</h1>'
                f"<pre>{_cell(f'{type(exc).__name__}: {exc}')}</pre></section></main></body></html>"
            )
            response = _page(500, body)
        self.send_response(response.status)
        self.send_header("Content-Type", response.content_type)
        self.send_header("Content-Length", str(len(response.body)))
        for name, value in response.headers:
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(response.body)

    def log_message(self, format: str, *args: Any) -> None:
        return


class _Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address: tuple[str, int], workdir: Path) -> None:
        super().__init__(address, _Handler)
        self.workdir = workdir


class DashboardServer:
    """A loopback HTTP server for one workspace."""

    def __init__(self, workdir: Path, *, host: str = "127.0.0.1", port: int = 8000) -> None:
        self.workdir = Path(workdir)
        self._httpd = _Server((host, port), self.workdir)

    @property
    def url(self) -> str:
        host, port = self._httpd.server_address[:2]
        shown = "127.0.0.1" if host in ("0.0.0.0", "::") else host
        return f"http://{shown}:{port}/"

    def serve_forever(self) -> None:
        self._httpd.serve_forever()

    def server_close(self) -> None:
        self._httpd.server_close()

    def shutdown(self) -> None:
        self._httpd.shutdown()

    def __enter__(self) -> DashboardServer:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.server_close()


def serve(
    workdir: Path,
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    open_browser: bool = True,
) -> None:
    server = DashboardServer(workdir, host=host, port=port)
    print(f"dashboard: {server.url} (Ctrl-C to stop)", flush=True)
    if open_browser:
        with contextlib.suppress(Exception):
            webbrowser.open(server.url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        server.server_close()

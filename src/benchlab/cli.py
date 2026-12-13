"""Command line interface: one command to run, one to read the results."""

from __future__ import annotations

import argparse
import asyncio
import sys
from collections.abc import Sequence
from pathlib import Path

from benchlab import __version__
from benchlab.config import load_config
from benchlab.dashboard import serve as serve_dashboard
from benchlab.errors import BenchlabError
from benchlab.report import render_comparison, render_run_report
from benchlab.runner import run_evaluation
from benchlab.storage import RunStore
from benchlab.utils import load_dotenv


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="benchlab",
        description="Reproducible, statistically honest evaluation of language models.",
    )
    parser.add_argument("--version", action="version", version=f"benchlab {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    run_parser = sub.add_parser("run", help="run an evaluation from a YAML configuration")
    run_parser.add_argument("config", type=Path)
    run_parser.add_argument("--resume", metavar="RUN_ID", default=None)
    run_parser.add_argument("--limit", type=int, default=None, metavar="N")
    run_parser.add_argument(
        "--quiet", action="store_true", help="do not print per-item progress to stderr"
    )

    report_parser = sub.add_parser("report", help="render a Markdown report for a run")
    report_parser.add_argument("run_id")
    report_parser.add_argument("--workdir", type=Path, default=Path("runs"))
    report_parser.add_argument("--resamples", type=int, default=2000)
    report_parser.add_argument("--out", type=Path, default=None)

    compare_parser = sub.add_parser("compare", help="paired comparison of two runs")
    compare_parser.add_argument("run_a")
    compare_parser.add_argument("run_b")
    compare_parser.add_argument("--workdir", type=Path, default=Path("runs"))
    compare_parser.add_argument("--resamples", type=int, default=2000)
    compare_parser.add_argument("--out", type=Path, default=None)

    list_parser = sub.add_parser("list", help="list recent runs")
    list_parser.add_argument("--workdir", type=Path, default=Path("runs"))
    list_parser.add_argument("--limit", type=int, default=20)

    dashboard_parser = sub.add_parser(
        "dashboard", help="serve a local dashboard for the stored runs"
    )
    dashboard_parser.add_argument("--workdir", type=Path, default=Path("runs"))
    dashboard_parser.add_argument(
        "--host", default="127.0.0.1", help="bind address (default: loopback only)"
    )
    dashboard_parser.add_argument(
        "--port", type=int, default=8000, help="port to listen on (0 picks a free one)"
    )
    dashboard_parser.add_argument(
        "--no-browser", action="store_true", help="do not open a browser window"
    )
    return parser


def _cmd_run(args: argparse.Namespace) -> int:
    load_dotenv(Path(".env"))
    config = load_config(args.config)
    progress = None
    if not args.quiet:
        state = {"last": 0}

        def progress(done: int, total: int) -> None:
            if done == total or done - state["last"] >= 10:
                state["last"] = done
                print(f"\r{done}/{total} items", end="", file=sys.stderr, flush=True)

    outcome = asyncio.run(
        run_evaluation(
            config,
            resume=args.resume,
            limit=args.limit,
            progress=progress,
        )
    )
    if progress is not None:
        print(file=sys.stderr)
    summary = outcome.summary
    metric = summary.get("metric", "score")
    mean = summary.get("mean_score")
    line = f"{metric} {mean:.4f}" if isinstance(mean, float) else f"{metric} n/a"
    if isinstance(summary.get("ci_low"), float) and isinstance(summary.get("ci_high"), float):
        line += f" (95% CI {summary['ci_low']:.4f}-{summary['ci_high']:.4f})"
    print(
        f"run {outcome.run_id} {outcome.status}: "
        f"{outcome.scored}/{outcome.total} scored, {outcome.errors} errors, "
        f"{outcome.cache_hits} cache hits, {outcome.duration_s:.2f}s"
    )
    print(line)
    workdir_flag = "" if config.run.workdir == Path("runs") else f" --workdir {config.run.workdir}"
    print(f"report: benchlab report {outcome.run_id}{workdir_flag}")
    return 0


def _load_run(store: RunStore, run_id: str):
    run = store.get_run(run_id)
    if run is None:
        raise BenchlabError(f"unknown run {run_id!r} in {store.path}")
    return run


def _write_or_print(text: str, out: Path | None) -> None:
    if out is None:
        print(text)
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"wrote {out}")


def _cmd_report(args: argparse.Namespace) -> int:
    with RunStore(args.workdir) as store:
        run = _load_run(store, args.run_id)
        results = store.results(run.run_id)
    raw_path = args.workdir / run.run_id / "raw.jsonl"
    text = render_run_report(
        run,
        results,
        resamples=args.resamples,
        raw_path=raw_path if raw_path.is_file() else None,
    )
    _write_or_print(text, args.out)
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    with RunStore(args.workdir) as store:
        run_a = _load_run(store, args.run_a)
        run_b = _load_run(store, args.run_b)
        results_a = store.results(run_a.run_id)
        results_b = store.results(run_b.run_id)
    text = render_comparison(run_a, results_a, run_b, results_b, resamples=args.resamples)
    _write_or_print(text, args.out)
    return 0


def _cmd_list(args: argparse.Namespace) -> int:
    with RunStore(args.workdir) as store:
        runs = store.list_runs(limit=args.limit)
    if not runs:
        print(f"no runs in {args.workdir}")
        return 0
    print(f"{'RUN':<24} {'CREATED':<17} {'MODEL':<24} {'BENCH':<12} {'STATUS':<22} SCORE")
    for run in runs:
        summary = run.summary or {}
        score = summary.get("mean_score")
        shown = f"{score:.4f}" if isinstance(score, float) else "n/a"
        print(
            f"{run.run_id:<24} {run.created_at[:16]:<17} {run.model[:24]:<24} "
            f"{run.benchmark[:12]:<12} {run.status:<22} {shown}"
        )
    return 0


def _cmd_dashboard(args: argparse.Namespace) -> int:
    try:
        serve_dashboard(
            args.workdir,
            host=args.host,
            port=args.port,
            open_browser=not args.no_browser,
        )
    except OSError as exc:
        raise BenchlabError(
            f"cannot serve the dashboard on {args.host}:{args.port}: {exc}"
        ) from exc
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    handlers = {
        "run": _cmd_run,
        "report": _cmd_report,
        "compare": _cmd_compare,
        "list": _cmd_list,
        "dashboard": _cmd_dashboard,
    }
    try:
        return handlers[args.command](args)
    except BenchlabError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

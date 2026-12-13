# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] - 2026-12-13

The results became browsable: a local dashboard renders the runs already in the
workspace, and every score still carries its interval.

### Added

- `benchlab dashboard`: a loopback HTTP server over the run index, with a
  ranking table (score, 95% bootstrap interval, items, errors, cost, p50
  latency), a bar chart that draws the interval as a whisker, a
  cost-performance scatter that only appears when two runs have a price,
  per-run provenance, every item with its stored response and a failures
  filter, and Markdown, standalone HTML and JSON exports.
- `GET /api/runs` and `GET /api/runs/<run_id>` serve the same rows as JSON to
  another tool.
- Dashboard tests that drive the real HTTP surface against a run produced by
  the harness, and a CI smoke step that serves the dashboard and reads it back.

### Notes

- The dashboard is standard library only. It renders on the server, serves no
  JavaScript and sends a `script-src 'none'` content security policy, because
  model responses are untrusted text.
- Runs made with the mock adapter are labelled in the page; a mock score is a
  property of the mock and is never presented as a capability measurement.

## [0.1.0] - 2026-12-06

The harness, not the benchmark catalogue: one reproducible path from a YAML
configuration to a report with an interval.

### Added

- Strict YAML configuration with unknown-key rejection and a run fingerprint
  covering the model, benchmark parameters and decoding settings.
- `Model` protocol and three adapters: deterministic mock, OpenAI-compatible
  chat completions (OpenAI, Mistral, Ollama, vLLM, llama.cpp) and Anthropic
  Messages. API keys come from the environment only.
- Async runner with bounded concurrency, evenly spaced request starts,
  per-attempt timeouts, retries for 429/5xx/timeouts with exponential backoff
  and `Retry-After`, and per-item error isolation.
- SQLite response cache keyed by the model fingerprint and the exact request,
  plus resume support that refuses a changed configuration, benchmark version,
  model fingerprint or item set.
- SQLite run index and per-item results, with an append-only raw JSONL audit
  log containing the exact prompts and responses.
- `Benchmark` protocol and two benchmarks: a twelve-question bundled smoke test
  (CC0) and GSM8K (MIT), downloaded from the official URL and verified against
  a pinned SHA-256.
- Scoring for multiple choice, numeric answers, exact match, token F1 and
  unbiased pass@k, with extraction tested against realistic model formats.
- Bootstrap confidence intervals and paired bootstrap comparisons.
- Markdown report, paired comparison and `list` commands; cost, cache savings,
  latency percentiles and token counts.
- 128 tests and a GitHub Actions matrix on Python 3.11-3.14.

### Verified

- The offline smoke run produces 4/12 = 0.3333 (95% CI 0.0833-0.5833) and a
  second run is served entirely from cache (12 hits, no model calls).
- The GSM8K loader downloads all 1,319 test items, verifies the pinned hash and
  scores them through the same path.
- Adapter request/response handling is tested over `httpx.MockTransport`,
  including 429 with `Retry-After`, permanent 400s and non-JSON bodies.
- Resume after deleting one result records exactly one new attempt when the
  cache is cleared; with the cache intact it records one cache hit instead.
- `pytest`, `ruff check` and `ruff format --check` pass locally; CI runs the
  same commands.

### Notes

- Only two benchmarks are implemented; MMLU, ARC, TruthfulQA, HellaSwag, MATH,
  HumanEval, MBPP and IFEval are roadmap items, as are the judge, the sandbox,
  custom benchmarks, the arena and the dashboard.
- Latency is end-to-end model call time. Time-to-first-token and tokens per
  second are not recorded yet.
- The dashboard stack (Streamlit versus FastAPI + React) is deliberately not
  chosen in this release.

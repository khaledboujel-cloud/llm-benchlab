# llm-benchlab

A reproducible harness for evaluating language models: one interface for
hosted and local models, one interface for benchmarks, an async runner with a
response cache, and reports that never show a score without an interval.

The project exists because two numbers are easy to produce and hard to trust.
A score without its prompt, seed, model version and sample size is an anecdote;
a leaderboard without error bars invites readers to rank noise. Every design
decision here is aimed at making an evaluation auditable after the fact.

## Status

| Area | State |
| --- | --- |
| Async runner: concurrency, rate limiting, retries, timeouts | done |
| Response cache keyed by model, messages and decoding parameters | done |
| Resume an interrupted run without paying twice | done |
| SQLite index plus raw JSONL audit log | done |
| Model adapters: mock, OpenAI-compatible, Anthropic | done |
| Benchmarks: bundled smoke test, GSM8K | done |
| Scoring: multiple choice, numeric, exact match, token F1, pass@k | done |
| Bootstrap confidence intervals and paired significance tests | done |
| Markdown report and paired comparison | done |
| Local dashboard: ranking with intervals, cost curve, failure exploration, exports | done |
| MMLU, ARC, TruthfulQA, HellaSwag, MATH, HumanEval, MBPP, IFEval | planned |
| LLM-as-judge with position-bias controls | planned |
| Custom JSONL benchmarks and an Elo arena | planned |
| Docker sandbox for code execution | planned |

This is milestone one, not a finished evaluation platform. Only two benchmarks
are wired, and one of them is a twelve-question self-test. The README says so
in every place a number appears.

## Why the harness comes first

An evaluation pipeline has three failure modes that look identical in a results
table: the model was bad, the prompt was wrong, or the scorer was wrong. The
only way to separate them is to make each layer observable. Prompts and raw
responses are stored per item; scoring is pure and unit-tested; the runner
records retries, cache hits, latency and cost. A suspicious number can then be
traced back to the exact request that produced it.

## Installation

Python 3.11 or newer is required. The project is developed on 3.14.

```bash
git clone git@github.com:khaledboujel-cloud/llm-benchlab.git
cd llm-benchlab
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
cp .env.example .env             # add only the keys you use
```

## Quick start without an API key

The bundled smoke benchmark has twelve questions and a deterministic mock
model, so the whole pipeline can be exercised offline:

```bash
benchlab run configs/smoke-mock.yaml
```

```
run 20261206T093004Z-a171d8 completed: 12/12 scored, 0 errors, 0 cache hits, 0.28s
accuracy 0.3333 (95% CI 0.0833-0.5833)
report: benchlab report 20261206T093004Z-a171d8
```

```bash
benchlab report 20261206T093004Z-a171d8
benchlab list
benchlab dashboard
```

`benchlab dashboard` prints a loopback URL; the page shows every run in the
workspace, the one you just produced included.

Running the same configuration again makes no model calls:

```
run 20261206T093013Z-56bf43 completed: 12/12 scored, 0 errors, 12 cache hits, 0.10s
```

Run ids differ on every machine; the numbers above were measured locally. The
mock always answers `B`, so its 4/12 is a property of the mock, not a
capability measurement. It exists to prove that prompts, extraction, scoring,
caching, storage and reporting agree.

## Evaluating a real model

```bash
export OPENAI_API_KEY=...
benchlab run configs/gsm8k-openai.example.yaml
```

The same adapter speaks to any OpenAI-compatible endpoint, including Mistral,
OpenRouter, vLLM, llama.cpp and Ollama:

```bash
ollama pull llama3.2:3b
benchlab run configs/ollama.example.yaml
```

An Anthropic configuration differs only in the adapter name:

```yaml
model:
  type: anthropic
  name: claude-3-5-haiku-latest
  params:
    api_key_env: ANTHROPIC_API_KEY
    pricing:
      input_per_mtok: 0.80
      output_per_mtok: 4.00
```

API keys are read from the environment, never from YAML and never committed.
`.env` is git-ignored; `.env.example` documents the names.

## Configuration

```yaml
run:
  label: gsm8k-gpt-4o-mini
  workdir: runs

model:
  type: openai_compatible
  name: gpt-4o-mini
  label: GPT-4o mini
  params:
    base_url: https://api.openai.com/v1
    api_key_env: OPENAI_API_KEY
    pricing:
      input_per_mtok: 0.15
      output_per_mtok: 0.60

benchmark:
  name: gsm8k
  limit: 100

generation:
  temperature: 0.0
  max_tokens: 1024
  seed: 0

execution:
  concurrency: 4             # in-flight requests
  requests_per_second: 2     # evenly spaced starts
  timeout_s: 90              # per attempt
  max_attempts: 4            # retries for 429/5xx/timeouts only
  backoff_base_s: 2          # exponential backoff with full jitter
  backoff_max_s: 30

cache:
  path: .benchlab/cache.sqlite3
```

Configuration is validated strictly: unknown keys are errors, not silently
ignored. The run fingerprint covers the model, the benchmark parameters and
every decoding parameter, and is stored with the run.

## Commands

```bash
benchlab run <config.yaml>                 # start a run
benchlab run <config.yaml> --resume RUN_ID # fill in missing items
benchlab report RUN_ID                     # Markdown report to stdout
benchlab compare RUN_A RUN_B               # paired bootstrap comparison
benchlab list                              # recent runs
benchlab dashboard                         # local dashboard for the stored runs
```

All commands accept `--workdir` where relevant; `report`, `compare`, `list`
and `dashboard` default to `runs`.

## What is measured

A single run records, per item: the exact messages, the model response, the
extracted prediction, the score, retries, cache status, latency, token usage and
cost when pricing is configured. The SQLite index answers aggregate questions;
`runs/<run_id>/raw.jsonl` is the audit log.

The report includes:

- the metric with a 95% bootstrap interval over item scores;
- the number of scored items and errors;
- cost, cache savings, p50/p95 latency and token counts;
- the benchmark source, licence and metric;
- the configuration hash, code version and git commit.

`benchlab compare` pairs items by id and reports a paired bootstrap interval
and a two-sided p-value. A ranking without an interval is not produced;
`benchlab list` reports one score per run, and the report always carries the
interval.

### Statistics

The interval is a percentile bootstrap over per-item scores (2,000 resamples,
seeded for determinism). Comparisons use the difference between paired item
scores and a centred bootstrap under the null hypothesis. Pairing matters:
two independent intervals can overlap while the same model wins consistently on
the same questions. Twelve items produce a very wide interval, which is the
honest answer for twelve items.

## Dashboard

```bash
benchlab dashboard                     # http://127.0.0.1:8000/
benchlab dashboard --port 9000 --no-browser
```

One page for the runs already in the workspace, built so a number can be
checked without reading a JSONL file:

- a ranking table with the score, its 95% bootstrap interval, item count,
  errors, cost and p50 latency per run;
- a bar chart of the metric with the interval drawn as a whisker, because two
  overlapping intervals are not a ranking;
- a cost-performance scatter, shown only when at least two runs have both a
  score and a price (the mock reports `$0`, so it says so instead of drawing an
  empty plot);
- the provenance of the selected run: model fingerprint, benchmark version,
  config hash, git commit and dirty-tree flag;
- every item with its prediction, expected answer, latency and the stored
  response, plus a link that narrows the table to the failures;
- exports: the Markdown report, a standalone HTML snapshot, and JSON
  (`GET /api/runs`, `GET /api/runs/<run_id>`) for another tool.

Runs produced with the mock adapter are labelled as such in the page: their
score measures the harness, not a model.

Why the standard library instead of Streamlit or FastAPI + React: the
dashboard has to start on the machine that produced the runs, with the same
`pip install -e .` and no front-end toolchain, and it must not become a second
place where the numbers are computed. It renders the stored rows on the
server, serves no JavaScript at all, and sends a
`Content-Security-Policy: default-src 'none'; script-src 'none'` header, so a
model response containing markup is displayed as text and can never run.

## Benchmarks and licences

| Name | Source | Licence | Metric | Items |
| --- | --- | --- | --- | --- |
| `smoke` | bundled in this repository | CC0-1.0 | accuracy | 12 |
| `gsm8k` | [OpenAI grade-school-math](https://github.com/openai/grade-school-math) | MIT | accuracy (numeric match) | 1,319 test |

GSM8K is downloaded from the official URL and verified against a pinned
SHA-256; the dataset is not redistributed. A different file at the same URL is
an error, not a silent benchmark change. See [docs/benchmarks.md](docs/benchmarks.md)
for the full table, including planned benchmarks and their sources.

## Architecture

```
src/benchlab/
├── cli.py            run, report, compare, list
├── config.py         strict YAML schema and run fingerprint
├── models/           one protocol; mock, OpenAI-compatible, Anthropic
├── benchmarks/       one protocol; smoke and GSM8K
├── runner.py         concurrency, retries, cache, storage, accounting
├── cache.py          SQLite response cache
├── storage.py        SQLite run index and per-item results
├── metrics.py        extraction and scoring, including pass@k
├── stats.py          bootstrap intervals and paired tests
└── report.py         Markdown reports
```

The dependency direction is one-way: `runner` knows about models, benchmarks,
storage and statistics; none of them knows about the runner. Adapters can be
tested with `httpx.MockTransport`, benchmarks with a fixture file, and the
runner with a scripted model.

### Design notes

**Extraction is part of the benchmark.** A model that knows the answer but
formats it differently is scored wrong by a careless regex. Every extractor is
tested against the formats models actually produce: `Answer: B`, `(C)`,
`\boxed{D}`, `#### 42`, thousands separators, prose around the letter, and
answers that are absent. GSM8K answers are compared numerically after parsing
the `####` marker.

**The runner owns retries, not the adapters.** One policy applies to every
model: retry timeouts, transport failures, 429 and 5xx; never retry a 400.
Backoff is exponential with full jitter, and `Retry-After` is honoured. A
permanent failure is recorded as an item error and the rest of the run
continues.

**The cache key is the request.** It covers the model fingerprint, the full
message list, temperature, `max_tokens`, seed and stop sequences. Two models
cannot share a cached answer, and a greedy run cannot reuse a sampled one.

**Resume is a safety check, not a shortcut.** A run can only be resumed with
the same configuration fingerprint, benchmark version, model fingerprint and
item set; otherwise the runner refuses. Completed items are skipped, failed
items are retried.

**Raw data is local and may be sensitive.** `runs/` and `.benchlab/` are
git-ignored. Prompts and responses are stored verbatim, so treat a run
directory the way you would treat a log file.

## Testing

```bash
pytest                    # 137 tests
ruff check .              # lint
ruff format --check .     # formatting
```

The suite covers the parts that silently corrupt results:

- **Extraction and metrics**: a table of realistic answer formats, numeric
  parsing, exact match, token F1, pass@k against its closed form.
- **Statistics**: determinism under a seed, degenerate samples, paired
  comparisons with known outcomes.
- **Adapters**: request shape and response parsing over `httpx.MockTransport`,
  retryable versus permanent errors, missing keys, local endpoints without
  auth, cost computation.
- **Cache**: key sensitivity, persistence, corrupt rows becoming misses.
- **Runner**: end-to-end smoke run, cache hits eliminating calls, resume after
  a deleted result, retries, timeouts, concurrency limits, progress reporting.
- **Storage and reports**: round-trips, replacement, intervals, paired output,
  refusal to compare different benchmark versions.
- **CLI**: run, report, list, compare, file output, exit codes.
- **Dashboard**: pages rendered from a run the harness actually produced,
  HTML escaping of model text, the mock warning, the failure filter, the JSON
  endpoints and both exports, driven over real HTTP.

A GitHub Actions matrix runs the suite and the linters on Python 3.11 through
3.14.

## Roadmap

The next milestones, in order, each with a measurable acceptance check:

1. **Benchmark breadth** — MMLU, ARC, TruthfulQA, HellaSwag, MATH. Gate: each
   loader verified against a published sample and a pinned hash.
2. **Code benchmarks** — HumanEval and MBPP with sandboxed execution and
   pass@k. Gate: network-disabled container, resource limits, known-solution
   tests.
3. **Prompt sensitivity** — reworded prompts and shuffled choices, reported as
   score variance. Gate: identical seeds produce stable differences.
4. **Contamination checks** — n-gram overlap between test items and a reference
   corpus. Gate: flagged items are excluded reproducibly.
5. **LLM-as-judge** — explicit rubric, randomized answer order, judge different
   from the evaluated model, agreement measured on human-labelled samples.
6. **Custom benchmarks** — JSONL plus YAML, schema validation, the same
   reporting path.
7. **Arena** — pairwise comparisons with Elo/Bradley-Terry ratings.
8. **More adapters** — Hugging Face local inference; the OpenAI-compatible
   adapter already covers Ollama, vLLM and llama.cpp servers.

Milestone 8 of the previous list, the dashboard, shipped in 0.2.0; see
[Dashboard](#dashboard). A radar chart was deliberately left out: one metric
per run drawn as a radar would imply a multi-axis comparison the data does not
support.

## License

MIT. See [LICENSE](LICENSE). Benchmark datasets keep their own licences; see
[docs/benchmarks.md](docs/benchmarks.md).

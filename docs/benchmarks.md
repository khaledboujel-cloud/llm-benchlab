# Benchmarks

Each benchmark documents where its data comes from, under which licence, which
metric it reports, and whether the data is redistributed. A benchmark without
that information is not accepted into the registry.

## Implemented

| Name | Data | Licence | Metric | Size | Download |
| --- | --- | --- | --- | --- | --- |
| `smoke` | Written for this repository | CC0-1.0 | accuracy | 12 | none, bundled |
| `gsm8k` | [OpenAI grade-school-math](https://github.com/openai/grade-school-math) test split | MIT | accuracy (numeric match) | 1,319 | official raw URL, SHA-256 pinned |

### GSM8K

- **Source**: `https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl`
- **SHA-256**: `3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14`
- **Licence**: MIT, according to the repository's `LICENSE` file.
- **Redistribution**: the dataset is downloaded at first use, never committed.
- **Prompt**: solve step by step, then write the final answer as `#### <number>`.
- **Scoring**: the last number after `####` is parsed and compared numerically
  with a tolerance of `1e-6`; thousands separators are accepted.
- **Cache**: `~/.cache/benchlab/datasets/gsm8k-test.jsonl` (override with
  `BENCHLAB_DATA_DIR` or `benchmark.params.path`).
- **Version**: `test-3730d312`, derived from the content hash; changing the file
  changes the version and invalidates comparisons.

A local `path` is useful for a frozen copy, but the pinned hash is only checked
on the default download. Point `params.path` at a local file when the test
environment has no network and verify the file yourself.

### Smoke

The smoke benchmark is a pipeline self-test, not a capability benchmark. Its
twelve questions cover multiple choice and numeric extraction, so a run
exercises both scoring paths. It is bundled, needs no network and is licensed
CC0-1.0. Do not quote its score.

## Planned

None of the following is implemented yet. The table records the intended
source and licence so the decision is auditable when the loader lands; licences
must be re-verified against the upstream repository before release.

| Name | Intended source | Licence to verify | Metric |
| --- | --- | --- | --- |
| `mmlu` | Hendrycks et al., MMLU | MIT | accuracy |
| `arc` | AI2 Reasoning Challenge | CC BY-SA 4.0 | accuracy |
| `truthfulqa` | TruthfulQA | Apache-2.0 | accuracy |
| `hellaswag` | HellaSwag | MIT | accuracy |
| `math` | MATH (Hendrycks et al.) | MIT | exact match |
| `humaneval` | OpenAI HumanEval | MIT | pass@k, sandboxed |
| `mbpp` | Google MBPP | Apache-2.0 | pass@k, sandboxed |
| `ifeval` | Google IFEval | Apache-2.0 | constraint accuracy |

## Adding a benchmark

1. Subclass or implement the `Benchmark` protocol in
   `src/benchlab/benchmarks/`.
2. Report `name`, `version`, `description`, `metric_name`, `license` and
   `source`.
3. Load data from the official source, verify a pinned hash, and never
   redistribute restricted data.
4. Make the prompt builder deterministic and keep the reference answer in the
   item, not in a global.
5. Test extraction and scoring with known cases and a fixture file.
6. Register the builder in `benchmarks/__init__.py` and add a row above.

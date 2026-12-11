# AI Evaluation Portfolio

Evaluating LLM apps and agents the way you'd evaluate any experiment: real failure data, calibrated judges, metrics with uncertainty, and regression gates in CI.

## Projects

| # | Project | What it shows | Status |
|---|---------|---------------|--------|
| 1 | **RAG app + error analysis** | Traces, failure taxonomy, golden dataset from real failures | Planned |
| 2 | **LLM-as-judge calibration** | Rubric judge vs. human labels, Cohen's kappa, position/verbosity bias | Planned |
| 3 | **Promptfoo + Langfuse** | Evals from the command line, traces in a dashboard | Planned |
| 4 | **RAG evals** | Recall@k, faithfulness, metric table per component | Planned |
| 5 | **Agent evals** | Tool-call correctness, task completion (OpenAI Agents SDK) | Planned |
| 6 | **Evals in CI** | Build fails when eval scores drop | Planned |

## Repo layout

```
projects/        one folder per project, each with its own pyproject.toml
.github/         CI: lint, type check, tests (eval gate coming in project 6)
.devcontainer/   reproducible dev environment (Python 3.13, uv, Node for Promptfoo)
```

## Setup

```bash
uv sync                       # install dev tools into .venv
uv run pre-commit install     # run checks on every commit
cp .env.example .env          # then add your API keys
```

Add a new project:

```bash
uv init --package projects/<name>
uv add --package <name> <dependency>
```

## Checks

```bash
uv run ruff check . && uv run ruff format .   # lint + format
uv run mypy .                                 # type check
uv run pytest                                 # tests (skips `live` API tests)
uv run pytest -m live                         # tests that call real models
uv run pre-commit run --all-files             # everything at once
```

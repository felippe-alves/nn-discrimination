# Neural Discrimination Julia Runner

This repo now contains a Julia experiment runner that reproduces the current `algorithm.py` model semantics while executing full TOML-defined sweeps and persisting results into SQLite.

## Main entrypoints

- `make bootstrap`
- `make wizard`
- `make validate MANIFEST=manifests/example_experiment.toml`
- `make run MANIFEST=manifests/example_experiment.toml`
- `make resume MANIFEST=manifests/example_experiment.toml`
- `make summary MANIFEST=manifests/example_experiment.toml`
- `make test`

## LLM Agent Stub Path

The smallest LLM-agent simulator path is a separate Python runner that uses the same sweep dimensions (`config`, `d`, `f_d`) and writes comparable theory metrics into SQLite. The runnable dry-run manifest is:

- `make llm-validate MANIFEST=manifests/llm_agent_stub_example.toml`
- `make llm-run MANIFEST=manifests/llm_agent_stub_example.toml`
- `make llm-summary MANIFEST=manifests/llm_agent_stub_example.toml`

This example uses `provider = "fake"` and `agent_state_mode = "numeric"` so it executes without credentials. It stubs the agent loop with deterministic structured responses, persists interactions/final state, computes Julia-owned metrics, and exposes `llm_point_metrics` in the output SQLite for comparison-shaped queries beside the vector pipeline's `aggregate_results`.

Provider credentials can be placed in a local `.env` file copied from `.env.example`:

```sh
OPENAI_API_KEY=sk-your-key-here
OPENAI_BASE_URL=https://api.openai.com/v1
```

For OpenRouter, use:

```sh
OPENROUTER_API_KEY=sk-or-your-key-here
OPENROUTER_BASE_URL=https://openrouter.ai/api/v1
```

Shell environment variables still take precedence over `.env` values.

A live text-mode OpenRouter smoke test can be run with:

```sh
make llm-validate MANIFEST=manifests/llm_text_openrouter_example.toml
make llm-run MANIFEST=manifests/llm_text_openrouter_example.toml
make llm-summary MANIFEST=manifests/llm_text_openrouter_example.toml
python3 bin/llm_runner.py finalize --manifest manifests/llm_text_openrouter_example.toml
```

The refutation-ready pure-LLM phase experiment is defined in:

```sh
make llm-validate MANIFEST=manifests/llm_text_refutation_openrouter.toml
make llm-run MANIFEST=manifests/llm_text_refutation_openrouter.toml
make llm-summary MANIFEST=manifests/llm_text_refutation_openrouter.toml
python3 bin/llm_runner.py finalize --manifest manifests/llm_text_refutation_openrouter.toml
```

That manifest uses controlled text-only stance initialization, six repeated interaction macro-steps, rubric projection as the primary metric path, judge projection as a secondary sensitivity check, and stored expected phase labels for gate-based topology evaluation. After it completes, run:

```sh
python3 scripts/compare_llm_phase_diagram.py \
  --llm-manifest manifests/llm_text_refutation_openrouter.toml \
  --vector-manifest manifests/phase-diagram.toml \
  --artifact output/llm_text_refutation_report.json

Two optimized manifests are also included:

- `manifests/llm_text_phase_openrouter_exploratory.toml` for fast sparse screening with compact transcripts and deferred secondary projection
- `manifests/llm_text_refutation_openrouter_optimized.toml` for refutation-ready runs with cache-enabled execution and deferred secondary projection
```

## Design notes

- `make wizard` launches an interactive prompt that writes a complete TOML manifest into `manifests/` and validates it before returning.
- The Julia implementation follows the current Python code as the source of truth, including its current discriminator assignment and `config` handling.
- `f_d` is converted into the Python-style `num_discriminators` count using `round(Int, f_d * (num_agents ÷ 2))`, because the Python code mirrors discriminators into the B group from `num_agents ÷ 2`.
- Persistence is raw-plus-aggregated by default:
  - `runs`, `order_parameter_results`, and optional `frustration_results` store per-run outcomes.
  - `aggregate_results` stores per-point means and standard deviations.
- The runner uses Julia stdlib plus the system `sqlite3` binary, which avoids external package bootstrap in restricted environments while still using SQLite as the storage format.

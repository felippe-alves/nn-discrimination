# 02 Python Core

## Mission

Create the Python package skeleton for the separate LLM simulator. This includes the manifest parser, scale constants, state models, deterministic scheduler, issue-loader interface, fake backend, and CLI skeleton. You are not alone in the codebase. Inspect the repo first, do not revert unrelated changes, and keep your scope strictly separate from database, live-provider, and Julia-interop work.

## Read First

- `llm-plan.md`
- `Makefile`
- `src/manifest.jl`
- `src/cli.jl`
- `manifests/example_experiment.toml`
- current `git status --short`

Read the Julia manifest and CLI flow carefully so the Python CLI feels consistent with the repo, while remaining a separate implementation path.

## Owned Scope

Lock the Python package root to `llm_sim/`.

Recommended owned files:

- `llm_sim/__init__.py`
- `llm_sim/cli.py`
- `llm_sim/manifest.py`
- `llm_sim/scale.py`
- `llm_sim/state.py`
- `llm_sim/scheduler.py`
- `llm_sim/issues.py`
- `llm_sim/backends/__init__.py`
- `llm_sim/backends/fake.py`
- `llm_sim/commands/__init__.py`
- `llm_sim/commands/validate.py`
- placeholder command modules for `run`, `resume`, `summary` if needed
- `bin/llm_runner.py`
- `test/test_llm_core.py`

## Do Not Edit

- Julia source files
- LLM SQLite schema and persistence code
- live provider code
- replay recorder/loader
- Julia bridge code
- manifests or data files for the example and benchmark runs

If you need one of those, stop and report the exact interface you need.

## Required Interfaces

Create a Python CLI at `bin/llm_runner.py` with the command surface:

- `run --manifest PATH`
- `resume --manifest PATH`
- `validate --manifest PATH`
- `summary --manifest PATH`

Create manifest support for:

- `[experiment]`
- `[population]`
- `[sweep]`
- `[llm]`
- `[issues]`
- `[runtime]`

The package must use stdlib `tomllib` and stdlib `unittest`.

## Implementation Tasks

1. Create the package root `llm_sim/` and expose stable import paths.
2. Implement the fixed stance/trust scale in one place and reuse it everywhere.
3. Implement manifest parsing and validation for the LLM simulator schema.
4. Implement state models for:
   - agent identity
   - `A/B` group
   - discriminator flag
   - issue stances
   - directed trust state
   - bounded memory container
5. Implement a deterministic ordered-pair scheduler that matches the current repo's receptor/emitter pattern conceptually.
6. Implement an issue-loader interface that can later load `data/llm_issues_v1.json`, but do not create the data file here.
7. Implement a fake backend that returns deterministic structured outputs for tests.
8. Implement the CLI skeleton and route `validate` end to end now.
9. For `run`, `resume`, and `summary`, define stable command-module boundaries so later prompts can fill in behavior without changing CLI argument structure.

## Verification

Run:

```bash
python3 bin/llm_runner.py --help
python3 -m unittest discover -s test -p 'test_llm_*.py'
```

The tests should cover manifest parsing, state setup, scale mapping, and deterministic scheduling.

## Completion Report

Return:

- changed files
- final package layout
- manifest command surface
- tests added
- verification commands and results
- exact extension points left for `03`, `04`, and `06`

## Stop Conditions

Stop and report if:

- persistence logic becomes necessary to validate the core package shape
- you need live provider code to finish the fake backend path
- the CLI would need to change shape to accommodate later prompts

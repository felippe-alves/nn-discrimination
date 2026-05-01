# 00 Orchestrator

## Mission

Coordinate the full implementation of the LLM simulator plan using the worker prompts in this directory. Your job is to preserve file ownership boundaries, enforce the execution order, and ensure every worker returns code plus verification results. You are not alone in the codebase. Do not revert unrelated changes, and do not let one workstream overwrite another without reading and integrating the current file contents first.

If you are executing alone rather than delegating, you must still follow the worker boundaries and verification checkpoints exactly.

Default operating mode: launch each worker in a fresh execution context to avoid context-window saturation. Prefer a new thread if the environment supports it. Otherwise use a fresh agent or fresh context without inherited conversational history.

## Read First

- `llm-plan.md`
- `llm-plan-execution/README.md`
- `Makefile`
- `bin/runner.jl`
- `src/NeuralDiscrimination.jl`
- `test/runtests.jl`
- current `git status --short`

Before starting any edits:

1. inspect the repo state
2. confirm the dependency order from `README.md`
3. read each worker prompt before launching or executing it
4. prepare minimal file-based handoff instead of transcript-based handoff

## Owned Scope

- execution coordination
- worker sequencing
- status aggregation
- final acceptance check across worker outputs

You do not own any product code by default. If running alone, you may execute worker tasks in order, but you must respect each worker's `Owned Scope` and `Do Not Edit` sections while doing so.

## Do Not Edit

- do not make cross-cutting product edits just because they are convenient
- do not bypass worker ownership boundaries
- do not rewrite the existing vector simulator semantics
- do not switch the project to a hybrid LLM/classical simulator

Only `07-benchmark-integration.md` may perform small cross-cutting glue edits outside earlier worker scope.

## Required Interfaces

By the end of the full sequence, the repo must provide:

- a separate Python LLM simulator under `llm_sim/`
- a Python CLI at `bin/llm_runner.py` with `run`, `resume`, `validate`, `summary`
- Julia-owned pairwise theory helpers:
  - `order_parameters_from_pairwise(rho, eta, parties)`
  - `frustration_from_pairwise(rho, eta)`
- replay-backed deterministic tests
- a reduced benchmark path and comparison artifact

## Implementation Tasks

1. Start with `01-julia-metrics.md` and `02-python-core.md` in parallel if your environment supports it.
2. Launch each worker in a fresh context:
   - prefer a new thread
   - otherwise use a fresh agent or fresh context with no inherited chat history
3. Pass only the minimum required inputs to each worker:
   - the worker prompt
   - `llm-plan.md`
   - `llm-plan-execution/README.md`
   - the worker's `Read First` files
   - required dependency completion reports
4. Do not pass prior chat transcripts unless a hard blocker makes them necessary. Prefer file paths and short reports.
5. Do not start `03` until `02` has landed the package root, command skeleton, and core models.
6. Do not start `04` until `02` has landed the state, scale, and scheduler interfaces.
7. Do not start `05` until `04` has defined the prompt and provider call contract.
8. Do not start `06` until `01` and `03` have both completed and their interfaces are verified.
9. Do not start `07` until `01` through `06` are complete and each has produced a completion report.
10. Require each worker to report:
   - changed files
   - checks run
   - checks not run
   - blockers
   - unresolved risks
11. Treat the completion report as the default handoff artifact. Do not require a worker-to-worker conversational replay.
12. Reject any worker completion that:
   - edits files outside owned scope without explicit permission from the plan
   - skips listed verification without a real blocker
   - silently changes vector-model behavior
13. In the final pass, run the global verification commands from `README.md`.

## Verification

Worker-level:

- every worker must run the verification commands listed in its own prompt

Global:

```bash
make test
python3 -m unittest discover -s test -p 'test_llm_*.py'
python3 bin/llm_runner.py validate --manifest manifests/llm_example.toml
python3 bin/llm_runner.py run --manifest manifests/llm_example.toml
python3 bin/llm_runner.py summary --manifest manifests/llm_example.toml
python3 scripts/compare_llm_phase_diagram.py --llm-manifest manifests/llm_benchmark.toml --vector-manifest manifests/example_experiment.toml
```

## Completion Report

Return a single consolidated report with:

- worker completion status
- changed files by worker
- verification run by worker
- global verification results
- remaining risks
- any follow-up work explicitly left out of scope

## Stop Conditions

Stop and report immediately if:

- a dependency did not deliver a required interface
- a worker needs to edit files outside its owned scope before `07`
- repo state changed unexpectedly in a way that conflicts with active ownership
- a required verification command fails and the failure is not clearly attributable to the current worker's scope

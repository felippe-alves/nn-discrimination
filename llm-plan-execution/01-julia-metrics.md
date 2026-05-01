# 01 Julia Metrics

## Mission

Implement backend-agnostic Julia helpers for the theory metrics, refactor the current vector simulator to use them, and add regression tests that prove existing vector semantics remain unchanged. You are not alone in the codebase. Inspect the repo first, do not revert unrelated changes, and do not touch Python code.

## Read First

- `llm-plan.md`
- `src/NeuralDiscrimination.jl`
- `src/model.jl`
- `test/runtests.jl`
- current `git status --short`

Read the current metric path carefully before editing. Confirm how `order_parameters`, `frustration`, `_pairwise_matrices`, and the current tests fit together.

## Owned Scope

Recommended owned files:

- `src/metrics.jl` as the new shared metric home
- `src/model.jl` to call the shared helpers
- `src/NeuralDiscrimination.jl` to include/export the new helpers
- `test/runtests.jl` for shared-helper and regression tests

You may create additional Julia-only helper files if they remain within this scope.

## Do Not Edit

- `llm_sim/`
- `bin/llm_runner.py`
- Python tests
- manifests, issue-bank data, replay fixtures
- SQLite schema for the LLM simulator

If you think a Python or non-owned file must change, stop and report it. Do not make the change here.

## Required Interfaces

Deliver these Julia interfaces:

- `order_parameters_from_pairwise(rho, eta, parties)`
- `frustration_from_pairwise(rho, eta)`

Requirements:

- `rho` is a square pairwise ideology-overlap matrix
- `eta` is a square directed trust/affect matrix
- `parties` is an `A/B` label vector used to derive the group matrix
- formulas must match the existing vector model semantics

## Implementation Tasks

1. Create shared Julia helpers that compute the group matrix and theory metrics from pairwise data.
2. Refactor the vector model so `measure_model`, `order_parameters`, and `frustration` use the shared helpers rather than duplicating logic.
3. Preserve the current formulas exactly. This is a refactor, not a model change.
4. Export the new helpers from `src/NeuralDiscrimination.jl`.
5. Add tests for:
   - a hand-built `rho/eta/parties` example with known outputs
   - the existing vector-model path to prove the refactor did not change results
6. Keep the public behavior of the current Julia runner stable.

## Verification

Run:

```bash
make test
```

If tests fail, fix the failure within this scope before reporting completion.

## Completion Report

Return:

- changed files
- helper interfaces added
- regression tests added
- verification command and result
- any assumptions

## Stop Conditions

Stop and report if:

- you cannot express the new helpers without changing vector-model semantics
- a required test depends on Python or LLM-specific code
- another worker changed your owned files in a way that requires coordination

# 06 Julia Interop / Summary

## Mission

Implement Julia-side ingestion of LLM final-state data, Julia-owned metric computation over LLM outputs, a Python bridge that invokes Julia for final metrics, and the LLM summary/report path that uses Julia formulas. You are not alone in the codebase. Inspect the repo first, preserve the helpers from `01`, and build on the persistence contracts from `03`.

## Read First

- `llm-plan.md`
- `llm-plan-execution/01-julia-metrics.md`
- `llm-plan-execution/03-python-persistence-resume.md`
- all files created by `01` and `03`
- `src/NeuralDiscrimination.jl`
- `src/database.jl`
- `src/runner.jl`
- current `git status --short`

Understand the Julia export surface and current summary conventions before adding a second backend path.

## Owned Scope

Recommended owned files:

- `src/llm_metrics.jl`
- `src/NeuralDiscrimination.jl` to include/export new LLM metric entrypoints
- `bin/llm_metrics.jl`
- `llm_sim/julia_bridge.py`
- Julia and Python tests for the bridge and LLM metric path

You may add Julia-only helper files if they remain dedicated to LLM final-state ingestion and metric computation.

## Do Not Edit

- prompt templates and policy semantics
- provider/replay code
- benchmark manifests and issue-bank data

Avoid changing the `01` helper formulas. Reuse them.

## Required Interfaces

Required behavior:

- read final LLM stance and trust state from SQLite or a stable bridge input
- build final `rho` from issue stance vectors
- build final `eta` from directed trust values
- compute `r_w_mu`, `r_mu_c`, `r_c_w`, and optional frustration in Julia
- expose a Python-callable Julia bridge path
- support LLM summary output using Julia-owned formulas

Recommended bridge path:

- `bin/llm_metrics.jl` as a thin Julia CLI
- `llm_sim/julia_bridge.py` shells out to that CLI and parses stable machine-readable output

## Implementation Tasks

1. Implement Julia functions that ingest LLM final-state data and call the shared pairwise helpers from `01`.
2. Export the new LLM metric entrypoints from `src/NeuralDiscrimination.jl`.
3. Add a thin Julia CLI wrapper at `bin/llm_metrics.jl` so Python does not need to embed Julia logic.
4. Implement `llm_sim/julia_bridge.py` that invokes the Julia CLI and returns stable metric data.
5. Connect LLM summary behavior to Julia-owned metrics without violating persistence ownership from `03`.
6. Add tests for:
   - Julia-side LLM metric computation from known inputs
   - Python bridge invocation and parsing
   - summary behavior over LLM data

## Verification

Run:

```bash
make test
python3 -m unittest discover -s test -p 'test_llm_*.py'
```

## Completion Report

Return:

- changed files
- Julia entrypoints added
- bridge contract
- verification commands and results
- any glue still left for `07`

## Stop Conditions

Stop and report if:

- `01` did not land reusable pairwise helpers
- `03` did not land stable final-state persistence
- the bridge would require moving metric ownership out of Julia

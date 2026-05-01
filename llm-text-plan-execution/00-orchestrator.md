# 00 Text Agent Orchestrator

## Mission

Coordinate the implementation of the text-native LLM agent upgrade using the worker prompts in this directory. Your job is to preserve file ownership boundaries, enforce dependency order, launch each worker in a fresh Agent context, and ensure every worker returns code plus verification results.

You are not alone in the codebase. Do not revert unrelated changes. Do not let one workstream overwrite another without reading and integrating the current file contents first.

If you are executing alone rather than delegating, you must still follow the worker boundaries, execution order, and verification checkpoints exactly.

## Read First

- `llm-text-plan.md`
- `llm-text-plan-execution/README.md`
- all worker prompts in `llm-text-plan-execution/`
- `llm-plan.md`
- `llm-plan-execution/README.md`
- `llm_sim/manifest.py`
- `llm_sim/state.py`
- `llm_sim/prompts.py`
- `llm_sim/schemas.py`
- `llm_sim/interaction.py`
- `llm_sim/db.py`
- `llm_sim/orchestrator.py`
- `llm_sim/julia_bridge.py`
- `src/llm_metrics.jl`
- current `git status --short`

Before starting edits:

1. inspect repo state
2. confirm dependency order from this README
3. read each worker prompt before launching or executing it
4. prepare minimal file-based handoff instead of transcript-based handoff

## Owned Scope

- execution coordination
- Agent launch sequencing
- dependency handoff summaries
- worker acceptance/rejection
- final global verification
- consolidated completion report

You do not own product code by default. If running alone, execute worker tasks in order and respect each worker's `Owned Scope` and `Do Not Edit` sections.

## Do Not Edit

- do not make cross-cutting product edits for convenience
- do not bypass worker ownership boundaries
- do not rewrite the Julia vector simulator
- do not rewrite the existing numeric LLM simulator behavior
- do not expose numeric stance/trust values to text-mode agents
- do not add real protected classes or demographic categories

Only `07-integration-benchmark.md` may perform small cross-cutting glue edits outside earlier worker scope.

## Required Interfaces

By the end of the sequence, the repo must provide:

- manifest-selected numeric/text LLM modes
- text-native agent state and personas
- text-only prompt templates and interaction outputs
- text source SQLite tables
- projection subsystem with `rubric`, `judge`, and `embedding` methods
- deterministic fake/replay support for text mode
- text example and reduced benchmark manifests
- projected numeric final state compatible with existing Julia metrics
- numeric-mode compatibility preserved

## Implementation Tasks

1. Start `01-manifest-compat.md` and `02-text-state-personas.md` in parallel if your environment supports fresh Agents.
2. Launch each worker in a fresh Agent context:
   - prefer a new thread
   - otherwise use a fresh agent/context with no inherited chat history
3. Pass only minimum required inputs:
   - worker prompt
   - `llm-text-plan.md`
   - `llm-text-plan-execution/README.md`
   - worker `Read First` files
   - required dependency completion reports
4. Do not start `03` until `01` and `02` complete.
5. Do not start `04` until `01` and `02` complete.
6. Do not start `05` until `02`, `03`, and `04` complete enough to provide text state, interaction, and persistence contracts.
7. Do not start `06` until `03` and `05` complete provider/projection contracts.
8. Do not start `07` until `01` through `06` complete and each has produced a completion report.
9. Require every worker to report:
   - changed files
   - checks run
   - checks not run
   - blockers
   - unresolved risks
10. Reject any worker completion that:
   - edits outside owned scope without explicit permission
   - skips listed verification without a real blocker
   - changes numeric-mode behavior silently
   - leaks numeric stance/trust into text-mode prompts or schemas
   - introduces real demographic or protected-class categories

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
python3 bin/llm_runner.py validate --manifest manifests/llm_text_example.toml
python3 bin/llm_runner.py run --manifest manifests/llm_text_example.toml
python3 bin/llm_runner.py summary --manifest manifests/llm_text_example.toml
python3 scripts/compare_llm_phase_diagram.py --llm-manifest manifests/llm_benchmark.toml --vector-manifest manifests/example_experiment.toml
python3 scripts/compare_llm_phase_diagram.py --llm-manifest manifests/llm_text_benchmark.toml --vector-manifest manifests/example_experiment.toml --artifact output/llm_text_phase_comparison.json
```

## Completion Report

Return one consolidated report with:

- worker completion status
- changed files by worker
- verification run by worker
- global verification results
- interfaces delivered
- remaining risks
- follow-up work explicitly left out of scope

## Stop Conditions

Stop and report immediately if:

- a dependency did not deliver a required interface
- a worker needs to edit outside its owned scope before `07`
- repo state changed unexpectedly in a way that conflicts with active ownership
- required verification fails for a reason outside the current worker's scope
- a design requires text-mode agents to see or emit numeric stance/trust values

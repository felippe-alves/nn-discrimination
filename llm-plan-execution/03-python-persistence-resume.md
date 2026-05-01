# 03 Python Persistence / Resume

## Mission

Implement the LLM simulator persistence layer, run status handling, resume semantics, and summary queries. Build on the package root and command skeleton from `02-python-core.md`. You are not alone in the codebase. Inspect the repo first, integrate existing Python files instead of replacing them, and keep your work out of provider, prompt-policy, and Julia-interop scope.

## Read First

- `llm-plan.md`
- `llm-plan-execution/02-python-core.md`
- all files created by `02`
- `src/database.jl`
- `src/runner.jl`
- current `git status --short`

Read the current Julia database and resume behavior carefully so your Python persistence model mirrors the same operational expectations where the plan says it should.

## Owned Scope

Recommended owned files:

- `llm_sim/db.py`
- `llm_sim/commands/run.py`
- `llm_sim/commands/resume.py`
- `llm_sim/commands/summary.py`
- Python support modules created specifically for run persistence
- `test/test_llm_persistence.py`

You may update previously created placeholder command modules from `02`.

## Do Not Edit

- Julia source files
- prompt templates and policy mapping
- provider adapter and replay modules
- Julia bridge modules
- benchmark manifests and issue-bank data

If cross-cutting glue seems necessary, stop and report it. `07` owns final glue.

## Required Interfaces

Implement LLM SQLite support with these tables:

- `llm_experiments`
- `llm_points`
- `llm_runs`
- `llm_agents`
- `llm_interactions`
- `llm_issue_stances_final`
- `llm_trust_final`
- `llm_run_metrics`

Required behavior:

- persist run status and per-point metadata
- support `run`, `resume`, and `summary`
- resume only at interaction boundaries
- preserve already persisted interactions on failure

## Implementation Tasks

1. Implement database initialization and schema management in Python using stdlib `sqlite3`.
2. Mirror the repo's current experiment lifecycle where it makes sense:
   - experiment registration
   - point expansion
   - run status tracking
   - resumable work detection
3. Implement persistence for:
   - experiment metadata
   - sweep points
   - run lifecycle
   - raw interactions
   - final issue stances
   - final trust state
   - final metrics placeholders or storage locations for later Julia ownership
4. Wire `run`, `resume`, and `summary` command modules to the persistence layer, even if later prompts still need to connect interaction execution and Julia metrics.
5. Add tests for:
   - schema creation
   - run status transitions
   - resume from a partially persisted interaction stream
   - summary queries over LLM tables

## Verification

Run:

```bash
python3 -m unittest discover -s test -p 'test_llm_*.py'
```

## Completion Report

Return:

- changed files
- schema delivered
- resume rules implemented
- command modules wired
- verification command and result
- any integration points left for `04`, `05`, or `06`

## Stop Conditions

Stop and report if:

- you need live provider behavior to complete persistence
- the command surface from `02` is missing or incompatible
- Julia metric ownership would need to be violated to finish summary support

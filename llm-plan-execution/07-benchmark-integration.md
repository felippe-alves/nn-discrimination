# 07 Benchmark / Integration

## Mission

Deliver the final integration pass: versioned issue-bank data, example and reduced benchmark manifests, end-to-end fake or replay-backed flow, reduced comparison script, and any small cross-cutting glue needed to connect interfaces that were already defined by earlier prompts. You are not alone in the codebase. Inspect the repo first, integrate existing work instead of rewriting it, and keep changes minimal outside your owned artifacts.

## Read First

- `llm-plan.md`
- `llm-plan-execution/README.md`
- all completion reports from `01` through `06`
- current `git status --short`

Before editing anything, confirm the actual interfaces delivered by earlier prompts and compare them against the locked defaults in `README.md`.

## Owned Scope

Primary owned files:

- `data/llm_issues_v1.json`
- `manifests/llm_example.toml`
- `manifests/llm_benchmark.toml`
- `scripts/compare_llm_phase_diagram.py`
- final integration tests under `test/test_llm_*.py`

Secondary authority:

- small cross-cutting glue changes outside earlier scope, only when needed to connect already-defined interfaces without redefining them

## Do Not Edit

- do not redesign earlier interfaces
- do not switch to a hybrid simulator
- do not change Julia metric formulas
- do not add always-live tests

If an earlier prompt delivered the wrong interface shape, report it explicitly rather than silently redesigning the system here.

## Required Interfaces

Deliver:

- a versioned 30-issue bank with abstract `A/B`-safe wording
- `manifests/llm_example.toml`
- `manifests/llm_benchmark.toml`
- an end-to-end fake or replay-backed run path
- a reduced comparison script that contrasts vector and LLM outputs at a qualitative level

The example manifest must validate with:

```bash
python3 bin/llm_runner.py validate --manifest manifests/llm_example.toml
```

## Implementation Tasks

1. Create `data/llm_issues_v1.json` with 30 stable, neutral civic/social issues and fixed IDs.
2. Create `manifests/llm_example.toml` for a small deterministic fake or replay-backed run.
3. Create `manifests/llm_benchmark.toml` for the reduced benchmark sweep.
4. Connect any remaining command wiring needed for:
   - validate
   - run
   - resume
   - summary
5. Add or repair only the smallest cross-cutting glue needed to make the earlier interfaces work together.
6. Implement `scripts/compare_llm_phase_diagram.py` that:
   - reads the reduced benchmark outputs
   - reads a vector baseline manifest or result set
   - summarizes qualitative directional trends rather than claiming numeric parity
7. Add integration tests for:
   - manifest validation
   - fake or replay-backed end-to-end run
   - summary output
   - reduced benchmark artifact generation
8. If the pure LLM bridge shows strong truth-seeking collapse, report that outcome explicitly. Do not pivot to a hybrid fallback here.

## Verification

Run:

```bash
make test
python3 -m unittest discover -s test -p 'test_llm_*.py'
python3 bin/llm_runner.py validate --manifest manifests/llm_example.toml
python3 bin/llm_runner.py run --manifest manifests/llm_example.toml
python3 bin/llm_runner.py summary --manifest manifests/llm_example.toml
python3 scripts/compare_llm_phase_diagram.py --llm-manifest manifests/llm_benchmark.toml --vector-manifest manifests/example_experiment.toml
```

If live credentials are unavailable, the example and benchmark must still run in fake or replay mode.

## Completion Report

Return:

- changed files
- issue-bank and manifest paths
- end-to-end checks run
- whether the qualitative directional behavior appeared
- blockers or deviations
- any remaining low-priority follow-ups

## Stop Conditions

Stop and report if:

- earlier prompts did not deliver compatible interfaces
- the only way to finish is to redesign prompt-policy, persistence, or Julia ownership
- end-to-end behavior fails for reasons outside the interfaces already owned by earlier prompts

# 05 Projection Layer

## Mission

Implement the projection subsystem that converts text-native final state into numeric matrices for Julia metric comparison. Agents must not see these numeric values. The projection result is derived state with method/version/provenance metadata.

Build on text state, text interactions, and text persistence from workers `02`, `03`, and `04`.

## Read First

- `llm-text-plan.md`
- `llm-text-plan-execution/README.md`
- completion reports from `02`, `03`, and `04`
- text state files created by `02`
- text interaction files created by `03`
- text persistence files created by `04`
- `llm_sim/db.py`
- `llm_sim/julia_bridge.py`
- `src/llm_metrics.jl`
- current `git status --short`

## Owned Scope

Recommended owned files:

- new projection module such as `llm_sim/projection.py`
- optional projection provider protocol module
- persistence glue only for projection outputs/provenance
- tests such as `test/test_llm_projection.py`

Small additions to `llm_sim/db.py` are allowed only for projection result persistence.

## Do Not Edit

- text prompt semantics
- provider/replay implementation internals
- Julia metric formulas
- numeric-mode fake/orchestrator behavior except additive projection hooks
- manifests and benchmark scripts

If live provider implementation seems necessary, stop and hand the contract to `06`.

## Required Interfaces

Projection methods:

- `rubric`
  - deterministic mapping from text stance/trust labels to numeric projected values
  - reproducible and default for local text examples
- `judge`
  - provider/evaluator interface
  - fake/replay compatible
  - no required live calls in tests
- `embedding`
  - embedding-style interface
  - fake/replay compatible
  - no required live calls in tests

Projection outputs:

- numeric final issue stance rows compatible with `llm_issue_stances_final`
- numeric final trust rows compatible with `llm_trust_final`
- projection method/version/provenance
- enough data for existing Julia bridge to compute metrics

## Implementation Tasks

1. Define a projection interface selected from manifest config.
2. Implement deterministic rubric projection.
3. Define judge and embedding provider contracts without requiring live provider calls.
4. Add fake-compatible implementations or stubs that can be completed by `06`.
5. Persist projection provenance.
6. Write projected numeric final state without changing text source state.
7. Add tests for:
   - rubric projection
   - judge interface behavior with fake provider
   - embedding interface behavior with fake provider
   - projection persistence
   - Julia bridge can compute metrics from projected numeric state

## Verification

Run:

```bash
python3 -m unittest discover -s test -p 'test_llm_*.py'
```

If this worker touches Julia bridge behavior, also run:

```bash
make test
```

## Completion Report

Return:

- changed files
- projection interfaces
- projection methods implemented
- persistence/provenance behavior
- tests added
- verification commands and results
- blockers
- unresolved risks
- handoff notes for `06` and `07`

## Stop Conditions

Stop and report if:

- projection requires text-mode agents to see numbers
- Julia metric formulas would need to change
- live provider calls are required for default tests

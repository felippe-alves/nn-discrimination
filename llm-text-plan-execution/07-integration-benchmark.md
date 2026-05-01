# 07 Integration / Benchmark

## Mission

Deliver final integration for text-native mode: manifests, CLI run/resume/summary wiring, end-to-end fake or replay-backed text run, projected Julia metrics, and a reduced comparison artifact. This worker may perform small cross-cutting glue edits needed to connect already-defined interfaces, but must not redesign earlier work.

## Read First

- `llm-text-plan.md`
- `llm-text-plan-execution/README.md`
- completion reports from `01` through `06`
- `llm_sim/commands/run.py`
- `llm_sim/commands/resume.py`
- `llm_sim/commands/summary.py`
- `llm_sim/orchestrator.py`
- `llm_sim/julia_bridge.py`
- `scripts/compare_llm_phase_diagram.py`
- `manifests/llm_example.toml`
- `manifests/llm_benchmark.toml`
- current `git status --short`

## Owned Scope

Primary owned files:

- `manifests/llm_text_example.toml`
- `manifests/llm_text_benchmark.toml`
- text integration tests under `test/test_llm_*.py`
- optional text comparison wrapper/script if needed

Secondary authority:

- small cross-cutting glue edits in command/orchestration modules only when needed to connect earlier interfaces
- small comparison-script updates only when needed to support text benchmark manifests

## Do Not Edit

- do not redesign manifest, text state, persistence, projection, or provider interfaces
- do not change Julia metric formulas
- do not break numeric example or benchmark behavior
- do not add always-live tests
- do not introduce real demographic categories

If earlier prompts delivered incompatible interfaces, report the exact mismatch rather than silently redesigning them.

## Required Interfaces

Deliver:

- text example manifest
- reduced text benchmark manifest
- `validate`, `run`, `resume`, and `summary` support for text mode
- text source state persisted in text tables
- projected numeric final state persisted for Julia metrics
- text-mode summary showing metrics from projection
- comparison artifact for text benchmark
- numeric example still passing

## Implementation Tasks

1. Confirm actual interfaces delivered by workers `01` through `06`.
2. Add `manifests/llm_text_example.toml`.
3. Add `manifests/llm_text_benchmark.toml`.
4. Wire CLI commands so manifest mode chooses numeric or text orchestration.
5. Ensure text run flow:
   - creates personas
   - initializes text issue stance narratives
   - runs text interactions
   - persists text source state
   - projects final state by selected method
   - writes numeric final state for Julia metrics
   - computes/summarizes Julia metrics
6. Update comparison path only as needed to accept text benchmark manifests and write `output/llm_text_phase_comparison.json`.
7. Add integration tests for:
   - text manifest validation
   - text fake end-to-end run
   - text summary metrics
   - text comparison artifact
   - numeric example unchanged

## Verification

Run:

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

Return:

- changed files
- manifest paths
- command wiring completed
- end-to-end checks run
- comparison artifact path
- whether numeric compatibility remained intact
- blockers or deviations
- remaining risks/follow-ups

## Stop Conditions

Stop and report if:

- earlier worker interfaces are incompatible
- completing text mode would require redesigning prior interfaces
- text mode cannot run without exposing numeric stance/trust to agents
- numeric example breaks for reasons outside this worker's glue scope

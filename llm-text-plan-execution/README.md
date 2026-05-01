# Text-Native LLM Agent Execution Pack

This directory contains the execution prompt pack for the text-native LLM agent upgrade described in [llm-text-plan.md](../llm-text-plan.md).

## Files

- `README.md`
- `00-orchestrator.md`
- `01-manifest-compat.md`
- `02-text-state-personas.md`
- `03-text-prompts-interactions.md`
- `04-text-persistence-resume.md`
- `05-projection-layer.md`
- `06-provider-fake-replay.md`
- `07-integration-benchmark.md`

## Locked Defaults

- Design note: `llm-text-plan.md`
- Existing numeric prompt pack remains untouched: `llm-plan-execution/`
- Python package root remains: `llm_sim/`
- Python CLI remains: `bin/llm_runner.py`
- Julia metric CLI remains: `bin/llm_metrics.jl`
- Existing numeric example remains: `manifests/llm_example.toml`
- Existing numeric benchmark remains: `manifests/llm_benchmark.toml`
- New text example manifest: `manifests/llm_text_example.toml`
- New text benchmark manifest: `manifests/llm_text_benchmark.toml`
- New text comparison artifact: `output/llm_text_phase_comparison.json`
- Text-mode agents must not see or emit numeric stance/trust values
- Numeric projections are derived artifacts only
- Projection method is manifest-selected: `rubric`, `judge`, or `embedding`
- Text source state must use abstract `A/B` groups only
- Python tests use stdlib `unittest`
- Default tests must not require live credentials

## Global Rules

- Every executor must inspect the repo first. At minimum: `git status --short`, the files listed in its prompt's `Read First`, and dependency outputs.
- The executor is not alone in the codebase. Do not revert unrelated changes. Do not overwrite concurrent work without reading current file contents first.
- Use a fresh Agent context for each worker. Prefer a new thread if available; otherwise use a fresh agent/context without inherited chat history.
- Pass only the minimum context to each worker:
  - worker prompt
  - `llm-text-plan.md`
  - this `README.md`
  - worker `Read First` files
  - required dependency completion reports
- Do not pass full chat transcripts between workers. Use compact completion reports.
- Workers must keep file ownership boundaries. Only `07-integration-benchmark.md` may perform small cross-cutting glue edits.
- Reject work that exposes numeric stance/trust values to text-mode agents.
- Reject work that breaks numeric-mode manifests, runs, summaries, or tests.

## Dependency Graph

```mermaid
flowchart TD
    O[00 Orchestrator]
    M[01 Manifest Compatibility]
    S[02 Text State and Personas]
    P[03 Text Prompts and Interactions]
    D[04 Text Persistence and Resume]
    X[05 Projection Layer]
    R[06 Provider Fake Replay]
    B[07 Integration Benchmark]

    O --> M
    O --> S
    M --> P
    S --> P
    M --> D
    S --> D
    S --> X
    P --> X
    P --> R
    X --> R
    M --> B
    S --> B
    P --> B
    D --> B
    X --> B
    R --> B
```

## Execution Order

Parallel start:

- `01-manifest-compat.md`
- `02-text-state-personas.md`

Then:

- `03-text-prompts-interactions.md`
- `04-text-persistence-resume.md`

Then:

- `05-projection-layer.md`

Then:

- `06-provider-fake-replay.md`

Final:

- `07-integration-benchmark.md`

Continuous coordination:

- `00-orchestrator.md`

## Expected Outputs

### `01-manifest-compat.md`

- manifest fields for numeric/text mode
- projection config fields
- persona/profile config fields
- compatibility tests proving existing numeric manifests still parse

### `02-text-state-personas.md`

- text-native state dataclasses/contracts
- persona profile generation interface
- deterministic fake profile support
- state/persona tests

### `03-text-prompts-interactions.md`

- text-only prompt templates and schemas
- receptor-only text interaction updates
- no agent-facing numeric stance/trust fields
- prompt/interaction tests

### `04-text-persistence-resume.md`

- text source SQLite tables
- text resume behavior
- persistence tests

### `05-projection-layer.md`

- projection subsystem
- `rubric`, `judge`, and `embedding` projection interfaces
- projected numeric final state compatible with Julia metrics
- projection tests

### `06-provider-fake-replay.md`

- fake/replay support for text personas, text interactions, judge projection, and embedding projection
- numeric fake path preserved
- provider/replay tests

### `07-integration-benchmark.md`

- text example and benchmark manifests
- CLI run/resume/summary glue
- text comparison artifact
- end-to-end tests

## Global Verification Commands

Run at the end of the full sequence:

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

If live provider hooks exist but no API credentials are available, fake or replay-backed tests remain the required default.

## Completion Report Format

Each worker must return:

- changed files
- required interfaces delivered
- checks run
- checks not run with reason
- blockers
- unresolved risks
- dependency handoff notes

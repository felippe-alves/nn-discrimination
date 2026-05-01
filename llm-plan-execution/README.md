# LLM Plan Execution Pack

This directory contains the execution prompt pack for the LLM simulator workstream described in [llm-plan.md](../llm-plan.md).

The original planning note said "8 Markdown files" but listed a runbook plus `00` through `07`. This pack follows the explicit file list:

- `README.md` runbook
- `00-orchestrator.md`
- `01-julia-metrics.md`
- `02-python-core.md`
- `03-python-persistence-resume.md`
- `04-agent-prompts-policy.md`
- `05-provider-replay.md`
- `06-julia-interop-summary.md`
- `07-benchmark-integration.md`

## Defaults Locked Across All Prompts

- Python package root: `llm_sim/`
- Python CLI entrypoint: `bin/llm_runner.py`
- Julia interop CLI: `bin/llm_metrics.jl`
- Example LLM manifest path: `manifests/llm_example.toml`
- Reduced benchmark manifest path: `manifests/llm_benchmark.toml`
- Versioned issue bank path: `data/llm_issues_v1.json`
- Replay fixture root: `test/fixtures/llm_replay/`
- Comparison artifact: `scripts/compare_llm_phase_diagram.py`
- Python test strategy: stdlib `unittest`, not `pytest`
- Group semantics: abstract `A/B`
- Stance and trust scale: `[-1, -0.5, 0, 0.5, 1]`
- Julia remains the source of truth for theory metrics

## Global Rules

- Every prompt is written for a Codex-style coding agent that can inspect files, edit code, run local commands, and report results.
- Every executor must inspect the repo first. At minimum: `git status --short`, the files listed in `Read First`, and any files created by dependencies.
- The executor is not alone in the codebase. Do not revert unrelated changes. Do not overwrite concurrent work without reading and integrating it.
- Use a fresh execution context for each worker. Prefer a new thread if the environment supports it. Otherwise spawn a fresh agent or fresh context without inheriting prior conversational history.
- Pass only the minimum context into each worker:
  - the worker prompt
  - `llm-plan.md`
  - `llm-plan-execution/README.md`
  - the files listed in that worker's `Read First`
  - any dependency completion reports that the worker strictly needs
- Do not pass full prior transcripts between workers. Use file-based handoff plus a short completion report instead.
- Only `07-benchmark-integration.md` may make small cross-cutting glue changes outside earlier worker ownership, and only when needed to connect already-defined interfaces.
- If a prompt cannot complete because a dependency did not deliver a required interface, the executor must stop and report the exact missing interface and file.
- Use stdlib modules where practical: `tomllib`, `sqlite3`, `json`, `subprocess`, `pathlib`, `unittest`.

## Dependency Graph

```mermaid
flowchart TD
    O[00 Orchestrator]
    J[01 Julia Metrics]
    P[02 Python Core]
    D[03 Python Persistence/Resume]
    A[04 Agent Prompts/Policy]
    R[05 Provider/Replay]
    I[06 Julia Interop/Summary]
    B[07 Benchmark/Integration]

    O --> J
    O --> P
    P --> D
    P --> A
    A --> R
    J --> I
    D --> I
    J --> B
    D --> B
    A --> B
    R --> B
    I --> B
```

## Execution Order

Parallel start:

- `01-julia-metrics.md`
- `02-python-core.md`

Then:

- `03-python-persistence-resume.md`
- `04-agent-prompts-policy.md`

Then:

- `05-provider-replay.md`

Then:

- `06-julia-interop-summary.md`

Final:

- `07-benchmark-integration.md`

Continuous coordination:

- `00-orchestrator.md`

## Prompt Roles and Expected Outputs

### `00-orchestrator.md`

Expected outputs:

- ordered execution status
- per-worker acceptance summary
- aggregated blocker/risk list

### `01-julia-metrics.md`

Expected outputs:

- shared Julia pairwise-metric helpers
- vector model refactored to call shared helpers
- Julia regression tests still passing

### `02-python-core.md`

Expected outputs:

- `llm_sim/` package skeleton
- manifest parser
- state models
- scheduler
- issue loader interface
- fake backend
- CLI skeleton
- Python core tests

### `03-python-persistence-resume.md`

Expected outputs:

- LLM SQLite schema
- persistence layer
- resume behavior
- summary query support
- persistence tests

### `04-agent-prompts-policy.md`

Expected outputs:

- emitter/receptor prompt templates
- JSON schema validation
- discrimination policy mapping
- interaction orchestration
- prompt/policy tests

### `05-provider-replay.md`

Expected outputs:

- provider adapter interface
- OpenAI-compatible backend
- replay recorder/loader
- replay-backed tests

### `06-julia-interop-summary.md`

Expected outputs:

- Julia-side LLM final-state metric computation
- Python Julia bridge
- LLM summary/report path using Julia formulas
- Julia and Python bridge tests

### `07-benchmark-integration.md`

Expected outputs:

- `data/llm_issues_v1.json`
- `manifests/llm_example.toml`
- `manifests/llm_benchmark.toml`
- final glue and integration fixes
- end-to-end fake or replay-backed run
- reduced comparison script

## Global Verification Commands

Run these at the end of the full sequence:

```bash
make test
python3 -m unittest discover -s test -p 'test_llm_*.py'
python3 bin/llm_runner.py validate --manifest manifests/llm_example.toml
python3 bin/llm_runner.py run --manifest manifests/llm_example.toml
python3 bin/llm_runner.py summary --manifest manifests/llm_example.toml
python3 scripts/compare_llm_phase_diagram.py --llm-manifest manifests/llm_benchmark.toml --vector-manifest manifests/example_experiment.toml
```

If live provider support is implemented but no API credentials are available, replay-backed tests remain the required default.

## Operator Guidance

- To avoid context-window degradation, run each worker in isolation:
  - new thread when available
  - otherwise a fresh agent or fresh context with no inherited chat history
- The only required handoff between workers is a compact completion report:
  - changed files
  - checks run
  - blockers
  - unresolved risks
- If a worker needs additional context, pass files, not long chat transcripts.
- If running with multiple agents, keep write scopes disjoint until `07`.
- If running with one agent, still follow the prompt order and treat owned scopes as hard boundaries.
- If `02` chooses helper module names beyond the locked paths above, record them in its completion report so later prompts can follow them exactly.
- Do not let any worker silently pivot to a hybrid simulator. If pure LLM behavior collapses toward consensus, `07` should report that result explicitly.

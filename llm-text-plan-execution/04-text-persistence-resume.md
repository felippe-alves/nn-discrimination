# 04 Text Persistence / Resume

## Mission

Add SQLite persistence for text-native source state and interaction transcripts. Preserve the existing numeric LLM tables and current numeric behavior. Do not migrate or backfill old numeric outputs.

Build on manifest compatibility from `01` and text state contracts from `02`. Do not implement projection or provider behavior here.

## Read First

- `llm-text-plan.md`
- `llm-text-plan-execution/README.md`
- completion reports from `01` and `02`
- `llm_sim/db.py`
- `llm_sim/orchestrator.py`
- `llm_sim/commands/run.py`
- `llm_sim/commands/resume.py`
- `llm_sim/commands/summary.py`
- text state files created by `02`
- current `git status --short`

## Owned Scope

Recommended owned files:

- `llm_sim/db.py`
- optional text persistence helper module such as `llm_sim/text_db.py`
- command modules only if needed to expose text resume status safely
- tests such as `test/test_llm_text_persistence.py`

## Do Not Edit

- prompt/schema/interaction modules
- projection modules
- provider/replay modules
- Julia source
- manifests and benchmark scripts
- numeric table semantics except additive schema creation

If cross-cutting glue seems necessary, stop and report it for `07`.

## Required Interfaces

Add text source-of-truth tables for new runs:

- text agent persona profiles
- text issue stance history and final state
- text directed trust history and final state
- text interaction transcripts
- projection provenance link points if needed by `05`

Existing numeric tables must remain intact:

- `llm_agents`
- `llm_interactions`
- `llm_issue_stances_final`
- `llm_trust_final`
- `llm_run_metrics`

Resume behavior:

- remains interaction-boundary based
- preserves already persisted text interactions
- resumes from next missing interaction
- does not mix incompatible replay/provider modes

## Implementation Tasks

1. Inspect current schema creation and run lifecycle.
2. Add text tables using `CREATE TABLE IF NOT EXISTS`.
3. Add insert/update helpers for persona, text stance, text trust, text interactions, and final text state.
4. Add read helpers needed by projection worker.
5. Keep old numeric summary behavior unchanged.
6. Do not backfill old numeric runs.
7. Add tests for:
   - text table creation
   - text source persistence
   - resume boundary calculation
   - numeric database behavior still passing
   - no migration/backfill assumptions

## Verification

Run:

```bash
python3 -m unittest discover -s test -p 'test_llm_*.py'
```

## Completion Report

Return:

- changed files
- text tables delivered
- persistence helper interfaces
- resume rules
- tests added
- verification command and result
- blockers
- unresolved risks
- handoff notes for `05` and `07`

## Stop Conditions

Stop and report if:

- text persistence requires changing existing numeric table meanings
- projection logic must be implemented to complete this worker
- command behavior would require cross-cutting orchestration changes before `07`

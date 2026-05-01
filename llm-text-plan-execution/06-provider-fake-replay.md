# 06 Provider / Fake / Replay

## Mission

Extend provider, fake, and replay support for text-native agents and projection methods while preserving the existing numeric fake/provider/replay behavior. Default tests must not require live credentials.

Build on text prompts/interactions from `03` and projection contracts from `05`.

## Read First

- `llm-text-plan.md`
- `llm-text-plan-execution/README.md`
- completion reports from `03` and `05`
- `llm_sim/backends/fake.py`
- `llm_sim/providers/base.py`
- `llm_sim/providers/openai_compat.py`
- `llm_sim/replay.py`
- text prompt/schema/interaction files created by `03`
- projection files created by `05`
- current `git status --short`

## Owned Scope

Recommended owned files:

- `llm_sim/backends/fake.py`
- `llm_sim/replay.py`
- provider modules under `llm_sim/providers/`
- text-mode fake helper modules if needed
- replay fixtures under `test/fixtures/llm_replay/`
- tests such as `test/test_llm_text_providers.py`

## Do Not Edit

- SQLite schema except provider metadata fields already defined by dependencies
- text prompt semantics
- projection mapping semantics except fake provider integration
- Julia source
- manifests and benchmark scripts

If integration requires command/orchestrator glue, stop and report it for `07`.

## Required Interfaces

Fake/replay support must cover:

- text persona generation
- text initialization stance narratives
- text emitter turns
- text receptor updates
- judge projection fake outputs
- embedding projection fake outputs

Provider behavior:

- still uses `complete_json(prompt, schema, seed, metadata) -> dict`
- returns plain dicts only
- validates schema-compatible text outputs
- does not require live credentials unless an explicit live backend is invoked

Replay behavior:

- key includes prompt hash, provider/model, seed, role, and context
- supports text-mode fixtures
- numeric replay tests still pass

## Implementation Tasks

1. Inspect existing fake backend and replay key behavior.
2. Extend fake backend to emit text-mode schema-compatible outputs.
3. Add fake judge and fake embedding responses compatible with projection contracts.
4. Ensure numeric fake behavior remains unchanged for numeric schemas.
5. Add or update replay fixtures for text-mode responses.
6. Add tests for:
   - text fake outputs validate
   - numeric fake outputs still validate
   - replay record/load round trip for text outputs
   - judge and embedding fake projection paths
   - no live API call required by default

## Verification

Run:

```bash
python3 -m unittest discover -s test -p 'test_llm_*.py'
```

## Completion Report

Return:

- changed files
- fake/provider/replay interfaces updated
- replay fixture format notes
- tests added
- verification command and result
- blockers
- unresolved risks
- handoff notes for `07`

## Stop Conditions

Stop and report if:

- text fake behavior would require changing prompt schemas
- replay support would require changing persistence ownership
- live provider calls become necessary for default tests

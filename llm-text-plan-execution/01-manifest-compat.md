# 01 Manifest Compatibility

## Mission

Extend the LLM manifest parser and validation so text-native mode can be selected while all existing numeric manifests remain valid. Define manifest fields for text-mode personas and projection settings, but do not implement text state, persistence, projection, or provider behavior here.

You are not alone in the codebase. Inspect current files first, do not revert unrelated changes, and keep your scope strictly limited to manifest compatibility and tests.

## Read First

- `llm-text-plan.md`
- `llm-text-plan-execution/README.md`
- `llm_sim/manifest.py`
- `llm_sim/commands/validate.py`
- `manifests/llm_example.toml`
- `manifests/llm_benchmark.toml`
- `test/test_llm_core.py`
- current `git status --short`

## Owned Scope

Recommended owned files:

- `llm_sim/manifest.py`
- `llm_sim/commands/validate.py` only if validation output needs to show text mode safely
- `test/test_llm_core.py` or a new manifest-focused test file
- optional docs/examples under `llm-text-plan-execution/` if needed for schema notes

## Do Not Edit

- text state/persona modules
- prompt/schema/interaction modules
- persistence/database modules
- projection modules
- provider/replay modules
- Julia source
- benchmark/example manifests except test fixtures created inside tests

If another file seems necessary, stop and report the missing interface.

## Required Interfaces

Extend manifest support with backward-compatible defaults:

- `agent_state_mode`: `"numeric"` by default, `"text"` when requested
- text persona/profile config with defaults suitable for fake/replay tests
- projection config:
  - `method`: one of `"rubric"`, `"judge"`, `"embedding"`
  - method version
  - provider/model fields for judge or embedding methods when needed
  - replay/fake mode fields compatible with existing runtime/provider conventions

Existing manifests without these fields must parse and validate as numeric mode.

## Implementation Tasks

1. Inspect current manifest dataclasses and parser defaults.
2. Add dataclasses or fields for mode, text persona config, and projection config.
3. Keep all current fields and command surfaces backward compatible.
4. Validate:
   - `agent_state_mode` is `numeric` or `text`
   - projection method is `rubric`, `judge`, or `embedding`
   - text-specific config is allowed only when compatible with text mode, or ignored safely with numeric mode if already present
5. Ensure `validate` still works for current numeric manifests.
6. Add tests for:
   - existing numeric manifest parses with numeric defaults
   - a minimal text manifest parses
   - invalid mode/projection values fail clearly
   - validate command remains stable

## Verification

Run:

```bash
python3 bin/llm_runner.py validate --manifest manifests/llm_example.toml
python3 -m unittest discover -s test -p 'test_llm_*.py'
```

## Completion Report

Return:

- changed files
- manifest fields added
- defaults and compatibility behavior
- tests added
- verification commands and results
- blockers
- unresolved risks
- handoff notes for workers `03`, `04`, `05`, and `07`

## Stop Conditions

Stop and report if:

- existing numeric manifests would require edits to remain valid
- parser changes require persistence or provider implementation
- text mode cannot be represented without changing the CLI command shape

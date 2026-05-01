# 05 Provider / Replay

## Mission

Implement the provider adapter interface, the first OpenAI-compatible backend, and the replay fixture recorder/loader used for deterministic testing. You are not alone in the codebase. Inspect the repo first, integrate the interfaces created by `04`, and keep live-provider assumptions isolated behind the provider layer.

## Read First

- `llm-plan.md`
- `llm-plan-execution/04-agent-prompts-policy.md`
- all provider call sites created so far
- current `git status --short`

Read the interaction and schema code before editing anything so you honor the already-defined provider contract.

## Owned Scope

Recommended owned files:

- `llm_sim/providers/__init__.py`
- `llm_sim/providers/base.py`
- `llm_sim/providers/openai_compat.py`
- `llm_sim/replay.py`
- provider-focused Python tests
- replay fixtures under `test/fixtures/llm_replay/` as needed for deterministic coverage

## Do Not Edit

- Julia source files
- persistence schema
- prompt templates and policy semantics
- benchmark manifests and issue-bank data

If integration needs a cross-cutting edit, stop and report it for `07`.

## Required Interfaces

Implement:

- `complete_json(prompt, schema, seed, metadata) -> validated object`

Required behavior:

- OpenAI-compatible live backend behind the interface
- replay mode that can record and load validated structured responses
- enforcement that replay-backed tests do not require live credentials

## Implementation Tasks

1. Implement the abstract provider interface in one place.
2. Implement an OpenAI-compatible backend that accepts prompt text, schema, seed, and metadata without leaking provider-specific response objects outward.
3. Implement replay support keyed by deterministic context, including:
   - prompt hash
   - provider/model
   - seed
   - agent role
   - interaction context
4. Ensure replay returns already validated structured objects so tests remain stable.
5. Enforce live vs replay mode rules in the provider layer or a thin adapter around it.
6. Add tests that:
   - pass with replay only
   - never require a live API call by default
   - validate fixture round-tripping

## Verification

Run:

```bash
python3 -m unittest discover -s test -p 'test_llm_*.py'
```

Do not add always-live tests.

## Completion Report

Return:

- changed files
- provider interface
- replay storage format
- tests added
- verification command and result
- any assumptions that `07` must honor for example manifests or run modes

## Stop Conditions

Stop and report if:

- the interaction layer from `04` does not provide a stable provider call contract
- replay support would require changing persistence or Julia ownership
- live-provider support would force non-stdlib test infrastructure

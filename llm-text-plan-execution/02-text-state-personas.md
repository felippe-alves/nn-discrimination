# 02 Text State / Personas

## Mission

Add text-native in-memory state models and persona contracts for text-mode LLM agents. Agents should have abstract persona profiles plus issue-specific stance narratives and directed trust attitudes. Do not implement prompts, persistence, projection, or live providers here.

You are not alone in the codebase. Inspect current state models first, preserve numeric-mode behavior, and keep this worker's scope focused on state contracts.

## Read First

- `llm-text-plan.md`
- `llm-text-plan-execution/README.md`
- `llm_sim/state.py`
- `llm_sim/scale.py`
- `llm_sim/orchestrator.py`
- `test/test_llm_core.py`
- current `git status --short`

## Owned Scope

Recommended owned files:

- new text state module such as `llm_sim/text_state.py`
- optional shared constants module for text labels
- deterministic fake persona support if it is purely local state generation and not provider/replay code
- tests such as `test/test_llm_text_state.py`

Small additions to `llm_sim/state.py` are allowed only if needed to share identity/group helpers without breaking numeric state.

## Do Not Edit

- manifest parser
- prompt/schema/interaction modules
- persistence/database modules
- projection modules
- provider/replay modules
- Julia source
- manifests or data files

If you need any of those, stop and report the exact interface needed.

## Required Interfaces

Define text-native state contracts for:

- persona profile:
  - value priorities
  - communication style
  - certainty tendency
  - openness to disagreement
  - short self-description
- issue stance narrative:
  - issue id
  - stance label
  - position summary
  - rationale
  - confidence label
  - optional last-updated interaction index
- directed trust attitude:
  - receptor id
  - emitter id
  - trust attitude label
  - trust rationale
  - confidence label
  - optional last-updated interaction index
- bounded text memory entries
- full text agent state combining identity, persona, issue stances, trust attitudes, and memory

Labels must be textual and must not be numeric values.

## Implementation Tasks

1. Create text-native dataclasses with validation.
2. Reuse existing abstract identity/group semantics.
3. Provide a deterministic profile generation interface suitable for fake/replay tests.
4. Provide helpers to build a text-mode population from identities and issue ids.
5. Initialize directed trust textually, not numerically.
6. Ensure text state can be serialized by later persistence workers without custom external dependencies.
7. Add tests for:
   - persona validation
   - stance/trust label validation
   - population construction
   - bounded memory
   - numeric state still works unchanged

## Verification

Run:

```bash
python3 -m unittest discover -s test -p 'test_llm_*.py'
```

## Completion Report

Return:

- changed files
- text state interfaces added
- label vocabulary chosen
- persona generation contract
- tests added
- verification command and result
- blockers
- unresolved risks
- handoff notes for workers `03`, `04`, `05`, `06`, and `07`

## Stop Conditions

Stop and report if:

- text state requires agent-facing numeric stance/trust
- numeric `AgentState` behavior would need to change
- persistence or provider code becomes necessary to finish this scope

# 03 Text Prompts / Interactions

## Mission

Implement text-mode prompt templates, strict text schemas, validation, memory summarization, and receptor-only interaction orchestration. Text-mode agents must not see or emit numeric stance or trust values.

Build on manifest compatibility from `01` and text state/persona contracts from `02`. Do not implement persistence, projection, or provider/replay internals here.

## Read First

- `llm-text-plan.md`
- `llm-text-plan-execution/README.md`
- completion reports from `01` and `02`
- `llm_sim/prompts.py`
- `llm_sim/schemas.py`
- `llm_sim/interaction.py`
- `llm_sim/memory.py`
- `llm_sim/policy.py`
- text state files created by `02`
- current `git status --short`

## Owned Scope

Recommended owned files:

- new text prompt module such as `llm_sim/text_prompts.py`
- new text schema module such as `llm_sim/text_schemas.py`
- new text interaction module such as `llm_sim/text_interaction.py`
- text memory helpers if separate from numeric memory
- tests such as `test/test_llm_text_prompts.py` and `test/test_llm_text_interaction.py`

Small additions to existing prompt/schema/interaction modules are allowed only to route by mode without changing numeric behavior.

## Do Not Edit

- persistence/database modules
- projection modules
- provider/replay modules
- Julia source
- benchmark/example manifests
- numeric prompt/schema semantics except mode-safe routing

If cross-cutting glue seems necessary, stop and report it for `07`.

## Required Interfaces

Text-mode prompt entrypoints:

- persona/initial stance prompt
- emitter prompt
- receptor prompt

Text-mode schemas:

- emitter output:
  - textual stance label
  - confidence label
  - position summary
  - utterance
- receptor output:
  - updated textual stance label
  - updated position summary
  - updated stance rationale
  - stance confidence label
  - updated trust attitude label
  - trust rationale
  - trust confidence label
  - memory summary

Interaction behavior:

- calls abstract `complete_json(prompt, schema, seed, metadata)`
- validates text fields and labels
- updates only receptor text state
- applies discrimination policy descriptor textually
- never asks for or stores agent-facing numeric stance/trust values

## Implementation Tasks

1. Define versioned text prompt templates.
2. Ensure base system text forbids real protected classes and numeric stance/trust outputs.
3. Add strict schemas or equivalent validators for text-mode outputs.
4. Render persona, issue stance, trust attitude, memory, and policy into prompts.
5. Implement text interaction orchestration with receptor-only mutation.
6. Keep numeric interaction behavior unchanged.
7. Add tests for:
   - prompt rendering excludes numeric stance/trust instructions
   - schema validation rejects unsupported fields
   - receptor-only state updates
   - memory update behavior
   - policy descriptor appears as text guidance

## Verification

Run:

```bash
python3 -m unittest discover -s test -p 'test_llm_*.py'
```

## Completion Report

Return:

- changed files
- text prompt entrypoints
- schema contracts
- interaction behavior
- tests added
- verification command and result
- blockers
- unresolved risks
- provider contract handoff for `06`

## Stop Conditions

Stop and report if:

- provider-specific response shapes leak into this layer
- text prompts require numeric stance/trust fields
- persistence or projection changes are required to continue

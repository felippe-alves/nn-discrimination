# 04 Agent Prompts / Policy

## Mission

Implement the LLM agent prompt templates, JSON schemas, discrimination policy mapping, interaction orchestration, memory summarization rules, and output validation/clamping. You are not alone in the codebase. Inspect the repo first, integrate with the Python core from `02`, and do not pull provider-specific logic into this layer.

## Read First

- `llm-plan.md`
- `llm-plan-execution/02-python-core.md`
- all files created by `02`
- `src/model.jl` for current `config` and bias semantics
- current `git status --short`

Read `compute_bias_matrix` and the current `config` handling carefully. Preserve the existing `config` and `f_d` semantics conceptually.

## Owned Scope

Recommended owned files:

- `llm_sim/prompts.py`
- `llm_sim/schemas.py`
- `llm_sim/policy.py`
- `llm_sim/memory.py`
- `llm_sim/interaction.py`
- tests such as `test/test_llm_policy.py` and `test/test_llm_prompts.py`

You may add small Python helper modules within `llm_sim/` if they stay inside this prompt-policy layer.

## Do Not Edit

- Julia source files
- SQLite schema or persistence code
- provider adapter implementations
- replay recorder/loader
- Julia bridge code
- benchmark manifests and issue-bank data

If you need a file outside this scope, stop and report the missing interface.

## Required Interfaces

Emitter output schema must provide:

- `stance_label`
- `stance_value`
- `utterance`

Receptor output schema must provide:

- updated stance
- updated trust score
- reaction summary

Policy mapping must expose:

- `bias_direction`
- `bias_strength`

The interaction layer must:

- render prompts from stable templates
- validate structured outputs
- clamp stance and trust values to the fixed scale
- update receptor state only

## Implementation Tasks

1. Define stable prompt templates for:
   - initialization stance elicitation
   - emitter turn
   - receptor turn
2. Keep prompts versionable and machine-renderable. Avoid hidden provider assumptions.
3. Implement JSON schema definitions or equivalent structured validators for emitter and receptor outputs.
4. Implement discrimination policy mapping from:
   - receptor group
   - emitter group
   - receptor discriminator flag
   - `config`
   - `d`
5. Preserve the current five `config` behaviors conceptually. Non-discriminators must map to neutral bias.
6. Implement memory summarization rules that keep a bounded, compact context rather than unbounded transcript growth.
7. Implement the interaction engine so it can call an abstract provider interface later without embedding provider logic here.
8. Add tests for:
   - prompt rendering
   - schema validation
   - scale clamping
   - policy mapping
   - receptor-only state updates

## Verification

Run:

```bash
python3 -m unittest discover -s test -p 'test_llm_*.py'
```

## Completion Report

Return:

- changed files
- prompt template entrypoints
- schema contracts
- policy mapping behavior
- verification command and result
- any required provider interface assumptions handed to `05`

## Stop Conditions

Stop and report if:

- provider-specific response shapes leak into this layer
- persistence changes are required to continue
- current `config` semantics are ambiguous after reading `src/model.jl`

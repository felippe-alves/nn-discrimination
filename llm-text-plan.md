# Text-Native LLM Agent Simulator Plan

## Summary

Upgrade the separate Python LLM simulator so agents can operate in a text-native mode. In this mode, agents reason over natural-language stance narratives, trust attitudes, rationales, memories, and abstract persona profiles. Numeric stance and trust values are not agent-facing state. Numeric matrices are derived later through an explicit projection layer only so the final state can still be compared with the Julia theory metrics.

The current numeric LLM simulator remains valid. This is an additive compatibility-preserving workstream, not a rewrite of the numeric path or the Julia vector simulator.

## Design Principles

- Agents must not see or emit numeric stance or trust values in text mode.
- Text source state is authoritative for text-mode runs.
- Numeric projections are derived artifacts with method/version/provenance metadata.
- The Julia metric path remains the source of truth for theory metrics after projection.
- All groups remain abstract `A/B`; do not introduce real protected classes or demographic realism.
- Tests must run without live provider credentials by using deterministic fake and replay paths.

## Text Agent State

Each text-mode agent keeps the existing identity shape:

- `agent_id`
- abstract `group` in `A/B`
- `discriminator`

Each text-mode agent also has a generated abstract persona profile:

- value priorities
- communication style
- certainty tendency
- openness to disagreement
- short self-description suitable for prompt context

Each issue stance is represented as text state:

- issue id
- stance label as text
- position summary
- rationale
- confidence label
- optional last-updated interaction index

Each directed trust relation is represented as text state:

- receptor id
- emitter id
- trust attitude label
- trust rationale
- confidence label
- optional last-updated interaction index

Memory remains bounded and textual. It should summarize interactions without accumulating unbounded transcripts.

## Text Interaction Flow

For each scheduled receptor/emitter/issue event:

1. The emitter receives its persona profile, current text stance on the issue, relevant memory, and a text-only output schema.
2. The emitter returns a textual stance label, confidence label, short stance summary, and utterance.
3. The receptor receives its persona profile, current text stance on the issue, current text trust attitude toward the emitter, the emitter utterance, relevant memory, and the discrimination policy descriptor.
4. The receptor returns an updated text stance record for that issue, an updated text trust record toward the emitter, and a compact memory summary.
5. External code validates the structured text response, updates only the receptor state, and persists source text state.

## Projection Layer

Projection converts final text-native state into numeric matrices only after a run completes.

Supported manifest-selected projection methods:

- `rubric`: deterministic label/rubric mapping for reproducible local tests.
- `judge`: separate evaluator provider interface that reads text state and returns projected values; default tests use fake/replay, not live calls.
- `embedding`: embedding-style interface for semantic stance overlap and trust projection; default tests use fake/replay, not live calls.

Only one projection method is active per run. Projection must persist:

- projection method
- projection version
- provider/model or fake/replay identity where relevant
- projected stance/trust values
- rho/eta/parties artifacts or enough final numeric state for Julia metrics

## Persistence

Add text source tables beside the current LLM tables. Do not repurpose existing numeric final-state tables as text source state. Do not migrate or backfill old numeric SQLite outputs.

Existing numeric tables remain the bridge to Julia metrics. Text-mode runs should populate those numeric final-state tables from projection output, not from agent-facing state.

## Compatibility

Current numeric manifests, fake-backed numeric runs, summaries, benchmark comparison, and Julia tests must keep passing. Text mode is selected by manifest fields and must not silently change numeric-mode behavior.

## Acceptance

The completed implementation should provide:

- text-mode manifest fields with numeric-compatible defaults
- text-native state models
- text prompt templates and strict schemas
- text source persistence and resume support
- projection methods `rubric`, `judge`, and `embedding`
- deterministic fake/replay support for text-mode tests
- text example and reduced text benchmark manifests
- summary/comparison output using Julia metrics over projected matrices

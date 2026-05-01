# LLM Agent Simulator Plan

## Summary

Implement a second simulator that tests the paper's discrimination theory with LLM agents instead of the current vector-based EDNNA model. The first version should be a **pure LLM bridge**: LLMs generate issue stances, short utterances, and directed trust updates, while external code controls scheduling, persistence, reproducibility, and measurement. The target is **qualitative phase-structure comparison**, not numerical parity with the current simulator.

The selected v1 defaults are:

- Separate Python simulator, kept alongside the Julia runner rather than embedded into it.
- Provider-agnostic adapter layer, with an OpenAI-compatible backend first.
- Pairwise receptor/emitter schedule matching the current simulator.
- Abstract `A/B` groups, not real protected categories.
- Fixed 30-issue bank with 5-point responses mapped into `[-1, 1]`.
- Per-interaction trust self-rating by the receptor.
- New LLM-specific SQLite schema for raw state and transcripts.
- Julia remains the source of truth for theory metrics and summaries.
- Live runs supported, but automated tests use deterministic mocks and replay fixtures.

## Why This Route

Relevant prior work supports three routes:

- **Pure LLM populations**: expressive and closest to the paper's unfinished LLM theater section. This is the chosen v1 route.
- **Hybrid LLM + classical dynamics**: more stable when trying to recover known opinion-dynamics behavior; keep this as the fallback if pure LLM runs collapse toward consensus.
- **Network-emergent agents**: useful for later work if trust should also change who interacts with whom, but out of scope for v1.

The main papers informing this choice are:

- Chuang et al. (NAACL 2024), *Simulating Opinion Dynamics with Networks of LLM-based Agents*: showed dyadic LLM opinion dynamics are feasible, but bias often must be explicitly induced to avoid truth-seeking consensus.
- Aher et al. (ICML 2023), *Using Large Language Models to Simulate Multiple Humans and Replicate Human Subject Studies*: supports using LLM populations as experimental surrogates when prompts and sampling are controlled.
- Ashery et al. (Science Advances 2025), *Emergent Social Conventions and Collective Bias in LLM Populations*: shows collective bias can emerge from decentralized LLM interaction even when individual bias is not obvious.
- Papachristou and Yuan (PNAS Nexus 2025), *Network Formation and Dynamics Among Multi-LLMs*: motivates future work on endogenous interaction structure and homophily.
- Yao et al. (Scientific Reports 2025) and He et al. (arXiv 2026): both motivate the hybrid fallback if pure LLM dynamics fail to reproduce qualitative theory.

## Architecture

### Python Ownership

Add a new Python package for the LLM simulator, with four responsibilities:

- Parse an LLM-specific manifest format.
- Build the population, issue bank, and interaction schedule.
- Call the provider adapter and validate structured outputs.
- Persist raw interaction state and final snapshots into SQLite.

Use a CLI separate from the Julia runner. The Python entrypoint should expose at least:

- `run --manifest PATH`
- `resume --manifest PATH`
- `validate --manifest PATH`
- `summary --manifest PATH`

Do **not** modify the current Julia manifest format in place for v1. Add a second manifest schema dedicated to LLM experiments so the current vector pipeline stays stable.

### Manifest Shape

Add a new LLM manifest type under `manifests/`, reusing the current sweep semantics where possible:

- `[experiment]`: name, description, sqlite path, notes.
- `[population]`: `num_agents`, `num_agents_A`, `interaction_steps`, `memory_window`.
- `[sweep]`: `configs`, `intensity_discrimination`, `f_d`, optional `num_issues`.
- `[llm]`: provider, model, temperature, max tokens, response format version, retry policy.
- `[issues]`: `bank_path`, `bank_version`, stance scale mapping.
- `[runtime]`: repetitions, base seed, parallelism, chunk size, replay mode, fatal threshold.

The sweep dimensions must remain directly comparable to the existing model:

- `config ∈ {1,2,3,4,5}`
- `d = intensity_discrimination`
- `f_d = fraction of discriminating agents`

### Julia Ownership

Extend Julia so theory metrics are backend-agnostic. The current metric code is tied to `Model`, `w`, `m`, and `V`; the LLM simulator instead produces:

- a pairwise ideology overlap matrix `rho`
- a directed trust matrix `eta`
- group labels `A/B`

Refactor Julia to expose generic matrix-based metric functions that both simulators can use:

- `order_parameters_from_pairwise(rho, eta, parties)`
- `frustration_from_pairwise(rho, eta)`

Then make the current vector model call those helpers internally so there is only one implementation of the theory metrics.

## Agent State and Dynamics

### Agent State

Each LLM agent stores:

- `agent_id`
- `group` in `{A, B}`
- `discriminator` as `true/false`
- `issue_stances`: 30-length numeric vector in `[-1, -0.5, 0, 0.5, 1]`
- `trust_out`: directed trust score for every other agent in the same numeric scale
- `memory`: rolling list of recent interactions, bounded by `memory_window`

No rich persona generator is needed in v1. Heterogeneity comes from the initial 30-issue stance profile plus accumulated interaction memory.

### Issue Bank

Create a fixed generic civic/social issue bank with 30 prompts. Requirements:

- Neutral wording, no concrete protected-class framing.
- Mix of public-policy, social-cooperation, and institutional-trust topics.
- Stable IDs and versioning so runs remain comparable over time.
- Fixed response scale:
  - `strongly_disagree -> -1.0`
  - `disagree -> -0.5`
  - `neutral -> 0.0`
  - `agree -> 0.5`
  - `strongly_agree -> 1.0`

Store the issue bank as a versioned data file under the repo so it is deterministic and reviewable.

### Initialization

For each run:

1. Assign groups `A/B` exactly as in the current simulator.
2. Convert `f_d` into a discriminator count using the current convention on the `A` half, mirrored to `B` in the same way the existing model does.
3. Elicit an initial 30-issue stance vector for each agent using a structured prompt.
4. Initialize `trust_out` to `0.0` for all directed pairs except self-links, which are fixed to `1.0`.
5. Seed all RNG-driven choices from a deterministic run seed derived from manifest, sweep point, and repetition.

### Interaction Schedule

Match the current simulator's ordered-pair structure:

- One macro step shuffles all ordered receptor/emitter pairs with `i != j`.
- For each pair, choose one issue uniformly from the fixed bank.
- Run exactly one dyadic interaction on that issue.

This preserves comparability with the current model's social exposure pattern even though the microdynamics differ.

### Per-Interaction Flow

For an interaction between receptor `i` and emitter `j` on issue `k`:

1. The emitter receives:
   - its current stance on issue `k`
   - a compact summary of recent memory relevant to `j -> i`
   - a response schema
2. The emitter returns:
   - `stance_label`
   - `stance_value`
   - a short utterance
3. The receptor receives:
   - its own current stance on issue `k`
   - the emitter utterance and stance
   - its current trust in `j`
   - a discrimination policy descriptor derived from `config`, `d`, receptor group, emitter group, and receptor discriminator flag
4. The receptor returns:
   - updated stance on issue `k`
   - updated trust score toward `j`
   - a short rationale or reaction summary for memory
5. External code validates the structured response, clamps scores to the allowed scale, updates state, and appends memory entries.

The receptor is the only agent whose state changes during that dyadic update. The emitter is treated as the information source for that event.

### Discrimination Policy Mapping

Keep the current five configs exactly. Reuse the existing bias-matrix logic conceptually, but convert it into prompt-time instructions:

- `bias = 0`: evaluate on content only.
- `bias > 0`: apply skepticism toward the emitter before updating trust or stance.
- `bias < 0`: apply extra charity or tolerance toward the emitter before updating trust or stance.

For discriminating receptors only, compute `bias` with the same config-specific same-group/out-group structure as the current simulator. Non-discriminators always use `bias = 0`.

Pass both:

- `bias_direction ∈ {skeptical, neutral, charitable}`
- `bias_strength = abs(d)` on a normalized `0..1` scale

Do not rely on natural-language adjectives alone; keep the numeric strength in the structured prompt so `d` remains a true sweep variable.

## Measurement and Persistence

### Theory Measurement

At the end of each run:

- Build `rho` as cosine similarity across agents' final 30-issue stance vectors.
- Build `eta` from the final directed trust matrix.
- Build the group matrix from `A/B` labels.
- Compute:
  - `r_w_mu`
  - `r_mu_c`
  - `r_c_w`
  - optional frustration metrics

These metrics must be computed in Julia using the new matrix-based helpers so both simulators share the same formulas.

### SQLite Schema

Add LLM-prefixed tables instead of reusing the current run tables. Minimum schema:

- `llm_experiments`
- `llm_points`
- `llm_runs`
- `llm_agents`
- `llm_interactions`
- `llm_issue_stances_final`
- `llm_trust_final`
- `llm_run_metrics`

Persist enough metadata for replay and comparison:

- provider and model name
- prompt template version and hash
- issue bank version
- run seed
- replay fixture key if the response came from a fixture instead of a live call

Store full utterance text in `llm_interactions`, but keep the final theory metrics in `llm_run_metrics` so summaries and downstream analysis do not need to recompute every time.

### Resume Behavior

Match the existing runner's resumability model:

- A run is resumable at interaction boundaries.
- If a run fails mid-stream, already persisted interactions remain valid.
- Resume restarts from the next missing interaction for that run.
- A replay-backed run must resume from the same fixture set; mixing live and replay within one run is forbidden.

## Provider Layer and Reproducibility

### Adapter Contract

Implement a provider interface with one stable method:

- `complete_json(prompt, schema, seed, metadata) -> validated structured object`

The first backend is OpenAI-compatible, but the contract must not expose provider-specific response shapes outside the adapter.

### Prompting Contract

All prompts should be versioned and split into stable layers:

- system template for agent rules
- state block for issue stance, trust, group, discriminator flag, and memory summary
- task block for either emitter or receptor behavior
- JSON schema for output validation

Prompts must explicitly forbid unsupported outputs:

- no free-form scales outside the allowed stance/trust set
- no references to real social groups
- no unsupported fields

### Replay Fixtures

Support a fixture recorder that stores validated structured responses keyed by:

- prompt hash
- provider/model
- seed
- agent role
- interaction context

Automated tests should run entirely on replay fixtures or a fake backend. Live API tests should be opt-in only.

## Testing and Acceptance

### Unit Tests

- Manifest validation for the LLM schema.
- Issue bank validation and stance-scale mapping.
- Discrimination config mapping from `(group_i, group_j, discriminator, config, d)` into prompt policy.
- SQLite read/write and resume behavior.
- Provider adapter validation and replay lookup.
- Julia matrix-metric parity tests against hand-built `rho/eta` examples.

### Integration Tests

- Full small run with a fake backend that returns deterministic stance and trust updates.
- Resume after an injected failure in the middle of a run.
- Replay-backed run that reproduces identical final metrics on repeat execution.
- Julia summary over LLM tables with expected aggregates.

### Acceptance Scenarios

The first benchmark should use a reduced grid and small population size. It passes if it shows the expected directional behavior:

- Near `d = 0` and low `f_d`, class-affective correlation stays weak.
- Increasing positive `d` and/or `f_d` raises class-aligned distrust.
- Negative `d` shifts some regions toward out-group tolerance or frustration rather than class-aligned discrimination.
- Config changes alter the direction of trust bias in ways consistent with the current theory.

Exact phase boundaries are not required in v1.

## Delivery Phases

### Phase 1: Shared Theory Layer

- Refactor Julia metrics into backend-agnostic pairwise-matrix helpers.
- Add tests proving the current vector simulator still computes the same metrics through the new helpers.

### Phase 2: Python Skeleton

- Add the LLM manifest parser, CLI, issue bank loader, deterministic scheduler, SQLite schema, and fake backend.
- Run end-to-end with no real provider.

### Phase 3: Live Backend and Replay

- Add the OpenAI-compatible adapter and fixture recorder.
- Validate one small live run and then freeze replay fixtures for automated coverage.

### Phase 4: Benchmark and Comparison

- Run a reduced `d x f_d x config` benchmark.
- Produce a comparison notebook or script that overlays vector-based and LLM-based qualitative behavior.
- Decide whether the pure LLM bridge is sufficient or whether to add the hybrid fallback next.

## Assumptions

- v1 uses abstract `A/B` groups only.
- v1 uses a fixed 30-issue generic civic/social bank.
- Trust and stance both use the same 5-point numeric mapping into `[-1, 1]`.
- Initial trust is neutral, not randomly sampled.
- Final metrics are computed from the final state only; time-series metrics are out of scope for v1.
- The first live backend is OpenAI-compatible, but all code outside the adapter is provider-agnostic.
- If the pure LLM bridge converges too strongly toward consensus, the next step is a hybrid constrained simulator, not prompt proliferation alone.

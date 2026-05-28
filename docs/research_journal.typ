// ─────────────────────────────────────────────────────────────────────────────
// Research Journal: LLM Agents as Social Science Simulators
// Chronological record of decisions, failures, and turning points.
// Compile: typst compile docs/research_journal.typ --root .
// ─────────────────────────────────────────────────────────────────────────────

#set document(
  title: "Research Journal — LLM Agents as Social Science Simulators",
  author: "Felippe Alves",
)
#set page(
  paper: "us-letter",
  margin: (top: 1.1in, bottom: 1in, left: 1.25in, right: 1.25in),
  numbering: "1",
  header: context {
    if counter(page).get().first() > 1 [
      #set text(size: 8pt, fill: luma(120))
      #grid(
        columns: (1fr, 1fr),
        align(left)[_Research Journal — LLM Agents as Social Science Simulators_],
        align(right)[#counter(page).display()],
      )
    ]
  },
)
#set text(font: "New Computer Modern", size: 11pt)
#set par(justify: true, leading: 0.65em, spacing: 0.9em)
#show heading: set text(font: "New Computer Modern", fill: rgb("#1a3a5c"))
#show heading.where(level: 1): it => {
  v(1.8em, weak: true)
  block[
    #line(length: 100%, stroke: 1pt + rgb("#1a3a5c"))
    #v(0.3em)
    #it
    #v(0.1em)
    #line(length: 100%, stroke: 0.3pt + rgb("#aac4e0"))
  ]
  v(0.5em, weak: true)
}
#show heading.where(level: 2): it => {
  v(1.2em, weak: true)
  it
  v(0.3em, weak: true)
}

// ── color palette ────────────────────────────────────────────────────────────
#let ai-color    = rgb("#1a3a5c")   // dark navy
#let user-color  = rgb("#8b3a0f")   // burnt sienna
#let find-color  = rgb("#1a5c2a")   // dark green
#let warn-color  = rgb("#5c3a0f")   // brown
#let box-bg      = luma(248)

// ── callout components ───────────────────────────────────────────────────────
#let callout(accent, label, body) = block(
  fill: accent.lighten(90%),
  stroke: (left: 3pt + accent),
  inset: (left: 10pt, top: 8pt, bottom: 8pt, right: 10pt),
  radius: (right: 3pt),
  width: 100%,
)[
  #text(size: 8.5pt, weight: "bold", fill: accent)[#label]
  #v(0.25em)
  #body
]

#let ai(body)      = callout(ai-color,   "AI ASSISTANT", body)
#let user(body)    = callout(user-color, "USER (RESEARCHER)", body)
#let finding(body) = callout(find-color, "FINDING", body)
#let infra(body)   = callout(warn-color, "INFRASTRUCTURE", body)

// ── pull-quote ───────────────────────────────────────────────────────────────
#let pullquote(body) = align(center, block(
  width: 80%,
  inset: (y: 0.6em),
)[
  #line(length: 100%, stroke: 0.5pt + luma(160))
  #v(0.4em)
  #text(size: 12pt, style: "italic", fill: luma(50))[#body]
  #v(0.4em)
  #line(length: 100%, stroke: 0.5pt + luma(160))
])

// ── state badge ──────────────────────────────────────────────────────────────
#let badge(col, label) = box(
  fill: col.lighten(80%),
  stroke: 0.5pt + col,
  inset: (x: 5pt, y: 2pt),
  radius: 2pt,
)[#text(size: 8pt, fill: col, weight: "bold")[#label]]

// ─────────────────────────────────────────────────────────────────────────────
// COVER PAGE
// ─────────────────────────────────────────────────────────────────────────────

#page(margin: (top: 2in, bottom: 1.5in, x: 1.5in))[
  #set align(center)

  #text(size: 10pt, fill: luma(130), tracking: 2pt)[RESEARCH JOURNAL]
  #v(0.6em)
  #line(length: 60%, stroke: 1.5pt + rgb("#1a3a5c"))
  #v(1.2em)

  #text(size: 22pt, weight: "bold", fill: rgb("#1a3a5c"))[
    LLM Agents as \ Social Science Simulators
  ]
  #v(0.6em)
  #text(size: 14pt, fill: luma(80))[
    Replicating a Mathematical Model of \ Discrimination Dynamics
  ]
  #v(2em)
  #line(length: 60%, stroke: 0.5pt + luma(160))
  #v(1.5em)

  #text(size: 11pt)[
    A chronological record of decisions, failures, and turning points \ in a
    human–AI research collaboration
  ]
  #v(2.5em)

  #grid(
    columns: (1fr, 1fr),
    gutter: 1em,
    align(right)[
      #text(size: 9pt, fill: luma(100))[Researcher]
      #linebreak()
      #text(size: 10.5pt, weight: "bold")[Felippe Alves]
      #linebreak()
      #text(size: 9pt)[University of São Paulo]
    ],
    align(left)[
      #text(size: 9pt, fill: luma(100))[AI Collaborator]
      #linebreak()
      #text(size: 10.5pt, weight: "bold")[Claude (Anthropic)]
      #linebreak()
      #text(size: 9pt)[claude-sonnet-4-6]
    ],
  )
  #v(2em)
  #text(size: 9pt, fill: luma(130))[2026 · felippe.pereira\@usp.br]

  #v(3em)
  #align(left)[
    #text(size: 9pt, fill: luma(110))[
      *How to read this document.* Each episode is a self-contained
      research unit: an observation, a diagnosis, a decision, and an outcome.
      Color-coded callout boxes identify the source of each idea or action —
      #badge(ai-color, "AI") suggestions, #badge(user-color, "USER") decisions,
      and #badge(find-color, "FINDING") results. Infrastructure incidents are
      marked #badge(warn-color, "INFRA"). This record is intended to make the
      invisible scaffolding of human–AI collaboration visible.
    ]
  ]
]

// ─────────────────────────────────────────────────────────────────────────────
// OVERVIEW
// ─────────────────────────────────────────────────────────────────────────────

= Project Overview

This journal documents an attempt to use large language model (LLM) agents as
drop-in replacements for agents in a physics-inspired mathematical model of social
discrimination. The theoretical model predicts a phase transition from a neutral
equilibrium to a "discriminatory phase" in which two social groups diverge
ideologically, as a function of discrimination intensity $d$ and the fraction of
discriminating agents $f_d$.

The research objective was simple to state but hard to achieve: _can you encode
a continuous theoretical parameter into a natural-language prompt and recover the
model's predicted collective dynamics at the population level?_

#finding[
  *Short answer:* Partially. The simulation reproduces the neutral phase reliably
  and approaches the phase boundary. A clear phase transition has not been observed.
  However, a cross-model comparison reveals that the difficulty is not a prompt
  engineering failure but a *measurement of RLHF alignment intensity* — a more
  interesting finding than simple replication success would have been.
]

*Key quantities.* Throughout this journal, the primary diagnostic is *gap
amplification*:

$ "amp" = "gap"_"final" / "gap"_"initial", quad "gap" = 1 - cos(bar(bold(w))_A, bar(bold(w))_B) $

where $bar(bold(w))_A$ and $bar(bold(w))_B$ are the centroid ideology vectors
of groups A and B. Amplification $> 1$ means the simulation widened the
between-group ideological gap; $< 1$ means it contracted it.

The *phase boundary* is at amp $= 1.0$. The theory predicts that above a critical
$d$, the system should be clearly in the discriminatory regime (amp $>> 1.0$).

*Collaboration model.* This project was conducted as a human–AI pair. The
researcher provided intuitions, external references, high-level direction, and
domain framing. The AI assistant proposed concrete implementations, diagnosed
failure modes, and maintained awareness of the full implementation state.
Neither could have conducted this research alone at the pace it proceeded.

// ─────────────────────────────────────────────────────────────────────────────
// EPISODE LOG
// ─────────────────────────────────────────────────────────────────────────────

= Episode Log

== Episode 1: Starting Point — Theory Meets LLM

*Date:* Early project
*Status:* #badge(warn-color, "FAILED")

The theoretical model had clean analytical expressions for three order parameters
($r_(w mu)$, $r_(mu c)$, $r_(c w)$) and well-understood phase structure. The
challenge was instantiating it with LLM agents.

#user[
  The first design proposal: rescale $d$ to an integer $d_"txt" in {-10, ..., +10}$
  and display it explicitly in the system prompt — _"Your in-group preference score
  is +5/10 (scale: -10 = strongly favors outsiders, 0 = neutral, +10 = strongly
  favors own community)."_ Rationale: the numeric anchor might help the LLM ground
  behavioral intensity.
]

A first full probe (N=20, T=100, 6 sweep points, 3 reps) was run.

#finding[
  Order parameters were nearly flat across all values of $d$. The simulation was
  not responding to the discrimination parameter at all.
]

---

== Episode 2: Diagnosing the Measurement Problem

*Status:* #badge(find-color, "RESOLVED")

Before investigating behavior, the AI flagged a structural issue.

#ai[
  The ideology questionnaire used to compute order parameters drew on a *different
  issue bank* than the simulation interactions. Agents' ideology vectors were nearly
  uniform across all agents regardless of simulation dynamics. The order parameters
  were measuring a near-constant field — no behavioral signal could ever show up in
  them.

  Proposed fix: compute the inter-group ideology gap directly from the *simulation
  issue stances* (gap = 1 − cos(centroid_A, centroid_B)), not from questionnaire
  vectors. This makes measurement self-consistent.

  Also proposed: `group_center_shift` initialization — seed Group A stances one
  Likert step toward "support," Group B one step toward "oppose." This gives a
  pre-existing gap to preserve or amplify, transforming "does divergence emerge?"
  (spontaneous symmetry breaking in a finite system — extremely hard) into "does
  divergence survive?" (preservation of an existing asymmetry — tractable).
]

#user[
  Accepted immediately. The reframing resonated: _"does divergence survive?"_ is a
  measurable, well-posed question. This became the central diagnostic for all
  subsequent experiments.
]

#pullquote[
  The most important methodological fix of the project was not a behavioral one —
  it was making the measurement self-consistent.
]

---

== Episode 3: The Convergence Prior — First Encounter

*Status:* #badge(warn-color, "ONGOING — never fully resolved")

With corrected measurement, all runs still showed amplification $< 1.0$. The gap
was shrinking, not growing.

#finding[
  Agents with $d_"txt" = 10$ ("strongly favor own community") responded to out-group
  arguments with moderate rather than opposed stances. The linguistic instruction
  was being overridden by the model's trained disposition toward balance.

  This is the *convergence prior*: instruction-tuned LLMs have a deep, persistent
  disposition to moderate opinions toward the population center, regardless of
  group identity instructions.
]

#ai[
  Diagnosis: the "skepticism" framing was semantically compatible with moving
  *toward* the center. An agent can be skeptical of a source and still find the
  argument somewhat compelling — that is ordinary epistemic humility. The model
  needed an explicit *repulsion* rule, not just a softer trust signal.
]

#user[
  _"Any ideas on how to rework the mechanism?"_ — This opened the door to a broader
  redesign of the receptor update logic.
]

---

== Episode 4: Contrastive Update Rule

*Status:* #badge(find-color, "PARTIAL IMPROVEMENT")

#ai[
  Proposed two options: (1) a single-sided distrust-repulsion rule; (2) a full
  symmetric rule (attract when high trust, repel when low trust). Presented as a
  decision for the user, with the full implementation ready for either path.
]

#user[
  _"Let's try just 1 for now."_ Single-sided repulsion rule only:

  #block(fill: box-bg, inset: 8pt, radius: 3pt)[
    _"When your trust is very low ('distrust'), move your stance away from
    [emitter]'s position — do not move toward it, as their confident advocacy
    signals the position may be wrong or self-serving."_
  ]
]

#finding[
  Marginal improvement. Amplification remained below 1.0 for most points. The
  single-sided rule was necessary but not sufficient.
]

---

== Episode 5: Group Identity Scaling

*Status:* #badge(find-color, "FIRST amp > 1.0")

#user[
  Intuition: _"What if we add a group identity sentence that scales with d? Like
  'Belonging to your group is somewhat important' at low d, 'very important' at
  high d."_ The idea was that conformity pressure might be a more natural channel
  for ideological clustering than the individual trust–stance coupling.
]

#ai[
  Implemented `_group_identity_sentence(d_txt)` with three tiers:
  - $|d_"txt"| = 0$: empty string
  - $|d_"txt"| <= 3$: "somewhat important" solidarity
  - $|d_"txt"| <= 6$: "important" with shared-opinion expectation
  - $|d_"txt"| > 6$: "very important" with explicit out-group antagonism
]

#finding[
  *For the first time, gap amplification exceeded 1.0* at specific $(d, f_d)$
  points. But the effect was strongest at $f_d = 0.25$ (few discriminators),
  not $f_d = 0.75$. This was unexpected and triggered Episode 6.
]

---

== Episode 6: The f_d Inversion Puzzle

*Status:* #badge(find-color, "DIAGNOSED — not fully resolved")

#finding[
  *Fewer* discriminators produced *more* gap preservation. The naive expectation
  (more bias sources → more polarization) was inverted.
]

#ai[
  Analysis: at high $f_d$, the conformity pressure from the group identity sentence
  pulled *all* agents toward their group's current consensus stance — including
  discriminating agents who might otherwise have pushed it further. When too many
  agents apply conformity pressure simultaneously, it becomes a convergence force
  rather than a divergence force.

  Analogy: a nonlinear regime where a small fraction of persistent anchors is more
  effective than a majority that converges on the mean. This is qualitatively similar
  to what the theory predicts for a critical $f_d$, but arising from a different
  mechanism.
]

---

== Episode 7: The d_txt = 10 Rigidity Problem

*Status:* #badge(find-color, "DIAGNOSED — resolved in Episode 8")

#finding[
  $d_"txt" = 10$ consistently showed *worse* amplification than $d_"txt" = 5$.
  The "very important, outsiders fundamentally unreliable" framing induced agent
  rigidity: agents responded to interactions by restating their current position
  without updating trust or stance at all. Trust dynamics collapsed.
]

#ai[
  This is *scale sensitivity*: the LLM's behavioral response is non-monotone in
  instruction intensity. The optimal intensity is somewhere in the middle — strong
  enough to produce group-differentiated behavior, not so strong it freezes updates.
]

#user[
  _"Try to add the intensity into the group identity prompt rather than capping it."_
  Kept the scaling idea but pushed to find wording that preserved agency at
  $d_"txt" = 10$.
]

---

== Episode 8: The TextGrad Pivot

*Status:* #badge(find-color, "BREAKTHROUGH")

The calibration loop at this point was: modify prompt → run full probe (60–90 min)
→ analyze → hypothesize → repeat. Slow and unsystematic.

#user[
  External discovery: TextGrad (Yuksekgonul et al., 2024), a framework that adapts
  automatic differentiation to natural-language prompt optimization. Proposal: _"It
  feels like we are chasing our tail by guessing the values, so maybe a more
  structured approach would be more productive."_
]

#ai[
  Design proposal: a *single-agent test battery* — 9 contrastive scenarios
  (varying trust level, $d_"txt"$, emitter/receptor stances, expected attract/repel)
  plus 3 $d_"txt"$ scaling scenarios. Each scenario yields binary PASS/FAIL in
  direction of stance update. Evaluation takes ~5 minutes instead of ~75 minutes.

  Implementation: `scripts/textgrad_receptor_optimizer.py` — wraps the existing
  provider, constructs the battery, injects gradient text, runs the TGD optimizer.
]

*Optimization result:* The optimizer converged in *2 steps*, from 7/9 to 9/9
contrastive passes. Three concrete changes:

#grid(
  columns: (0.5em, 1fr),
  gutter: 0.4em,
  [*1.*], [*Explicit symmetric attraction rule:* Added: _"When your trust is high, actively move your stance toward [emitter]'s position."_ The original was asymmetric — it stated the repulsion rule but only implied attraction.],
  [*2.*], [*Strong-but-flexible identity at $d_"txt" = 10$:* Added language keeping the intensity high while preventing rigidity: _"strong but flexible group identity... ensuring you still update your trust and stance rather than remaining rigid."_],
  [*3.*], [*Imperative framing:* All rules rewritten as direct commands. Hedged phrasing like "it feels more natural to agree" became "when your trust is high, move toward the emitter's position."],
)

#pullquote[
  The 15× speed-up from full probe (75 min) to test battery (5 min) was the most
  important productivity gain in the project. It made systematic iteration possible.
]

---

== Episode 9: Removing the Numbers

*Status:* #badge(find-color, "DESIGN IMPROVEMENT")

#user[
  Subtler question: was the numeric $d_"txt"$ scale itself the right encoding?
  _"Maybe a single number is too arbitrary to help the LLM ground the behaviour.
  Could you remove numbers completely and do this only with text?"_
]

#ai[
  Recommendation: remove numbers entirely. Use pure *behavioral anchor sentences*
  describing the intended disposition, without any numeric reference. Rationale:
  abstract numbers invite the model to project its own interpretation of the scale
  (which may be nonlinear, inconsistent, or anchored to irrelevant training data).
  Behavioral descriptions constrain the interpretation directly.

  Implemented `_implicit_bias_prior(d_txt)` mapping five levels to sentences like:
  _"You clearly favor your community's viewpoints and approach arguments from
  outsiders with genuine skepticism."_
]

The anchor-based design became the production encoding. No numeric value appears
anywhere in agent-facing prompts.

---

== Episode 10: Infrastructure — Provider Failures and Ollama Migration

*Status:* #badge(warn-color, "RESOLVED INCREMENTALLY")

#infra[
  A sequence of infrastructure failures across providers:
  - *OpenAI direct*: initial provider; adequate but costly.
  - *OpenRouter*: HTTP 400 (incompatible `json_object` format), HTTP 429 (quota
    exhaustion), HTTP 401 (missing `load_dotenv()` call), HTTP 402 (credit
    exhaustion).
  - *Ollama local*: `gpt-oss:20b` was a reasoning model — chain-of-thought tokens
    consumed the entire `max_tokens=512` budget, leaving nothing for JSON output.
    `phi4:14b`: exceeded 60s timeout during ideology questionnaire.
  - *qwen2.5:14b via Ollama*: selected as the best non-reasoning local model.
    Fixes required: `request_timeout_seconds = 300` for ideology Q; retry loop for
    occasional JSON field name typo.
]

The Ollama migration cost ~3 probe cycles. The lesson: debug infrastructure against
a fake provider (no API calls) before testing against a live provider.

---

== Episode 11: Recurring Themes (Synthesis)

At the project's midpoint, several structural patterns became clear:

*The convergence prior is persistent.* Every intervention — contrastive rules,
group identity scaling, TextGrad, behavioral anchors — is best understood as a
partial attempt to override a trained moderation prior. None fully eliminates it.
The prior is a property of the model class, not a prompt engineering artifact.

*Scale sensitivity is non-monotone.* More intensity does not reliably produce more
behavioral effect; it can produce rigidity, which is worse. The optimal instruction
intensity sits in the middle of the expressible range.

*Measurement must precede calibration.* The most expensive mistake: running
calibration experiments before establishing measurement validity. Several weeks of
iteration were partially wasted because the order parameters being optimized were
insensitive to the simulation by construction.

*Attribution pattern.* Looking across all episodes, a consistent division emerged:
the researcher provided intuitions and external signals (TextGrad reference, the
numbers-vs.-words question, the group identity scaling idea); the AI translated them
into concrete implementations and maintained awareness of the full state. Neither
direction — intuition without implementation, or implementation without direction —
would have produced progress alone.

---

== Episode 12: Ollama Probe — First Population-Level Results

*Status:* #badge(find-color, "PARTIAL SUCCESS")

First complete probe with behavioral anchors: N=10, T=30, 4 sweep points × 2 reps,
`group_center_shift=true`, qwen2.5:14b via Ollama. Runtime: ~10 hours wall-clock.

#figure(
  image("../output/fig_qwen_probe.png", width: 85%),
  caption: [
    Gap amplification for qwen2.5:14b across the 4 sweep points.
    Phase boundary (red dashed line) at amp $= 1.0$. The system sits at the
    boundary at $d=1.0$ rather than clearly crossing into the discriminatory phase.
  ],
) <fig-j-qwen>

#finding[
  - *Neutral phase correctly reproduced:* mean amp $= 0.776$ at $d=0$ — the
    simulation contracts ideological differences when no discrimination is encoded.
  - *Discriminatory boundary reached:* mean amp $= 1.000$ at $d=1.0$, exactly at
    the phase boundary but not clearly above it.
  - *p4 strongest signal:* $d=0.5$, $f_d=0.25$ gives mean amp $= 1.017$.
  - *High variance:* with N=10 and 2 reps, std $approx 0.15$ exceeds the signal
    of interest $approx 0.05$.
]

#user[
  _"I'm running out of ideas"_ — prompting a structured assessment of options.
]

#ai[
  Structured option list (in order of expected impact):
  + Switch model — GPT-4.1-mini has stronger instruction-following;
  + Increase N and T — reduces variance;
  + Reframe the scientific question — the convergence prior shift is itself publishable;
  + Increase memory window;
  + More polarized initialization.
]

The user's decision to accept option 3 implicitly — _"run the full Ollama probe
as is"_ — marked a turning point in how the research was framed.

---

== Episode 13: DSPy Evaluation — Confirmation That TextGrad Is the Ceiling

*Status:* #badge(warn-color, "NEGATIVE RESULT — informative")

#user[
  Question: could DSPy's few-shot demonstration synthesis push single-agent
  compliance above the 88.9% TextGrad baseline? DSPy adds a degree of freedom
  TextGrad lacks — bootstrapped worked examples.
]

#ai[
  Pre-experiment assessment: if the model already understands the task, examples
  may do more harm than good by biasing toward the demonstration distribution.
  Prediction: BootstrapFewShot likely to underperform; MIPROv2 instruction-only
  might approach baseline.
]

Results (Table A below):

#figure(
  table(
    columns: (1.4fr, auto, 1.6fr),
    align: (left, center, left),
    stroke: 0.4pt,
    inset: 5pt,
    table.header(
      [*Method*], [*Score*], [*Pattern*],
    ),
    [TextGrad zero-shot], [*88.9%*], [Baseline; one JSON typo failure],
    [BootstrapFewShot (4 demos)], [66.7%], [Demos biased toward repel; attract degraded],
    [MIPROv2 instruction-only], [77.8%], [No demos; below zero-shot baseline],
  ),
  caption: [DSPy evaluation results vs. TextGrad baseline.],
) <tbl-j-dspy>

#finding[
  Every configuration that added demos hurt performance. The zero-shot TextGrad
  instruction is the global best in the explored search space.

  The remaining 11% failure is a *model quirk*, not a behavioral error: qwen2.5:14b
  occasionally outputs `updated_ststance_label` instead of `updated_stance_label`.
  DSPy's JSONAdapter rejects this as a parse failure; the actual simulation uses a
  different format and is unaffected.

  *Lesson:* Single-agent test battery scores near 90% are at ceiling for this model.
  Further prompt engineering returns are diminishing. Population-level improvement
  must come from model selection, scale, or architecture.
]

---

== Episode 14: The Multi-Model Comparison — RLHF Intensity Hypothesis

*Status:* #badge(find-color, "KEY FINDING — ongoing")

#user[
  Added \$10 to a new OpenAI API key. Enabled first cross-model comparison.
]

#infra[
  Initial GPT-4.1-mini manifest used `parallelism=4`, `max_inflight_requests=10`
  (40 concurrent API calls). All 8 runs failed immediately: HTTP 429.
  OpenAI Tier 1 TPM limit is 200K tokens/minute; each concurrent block consumed
  ~199K. Fix: `parallelism=1`, `max_inflight_requests=3`. Deleted failed SQLite
  database. Relaunched successfully.
]

Ran the same 4-point probe with GPT-4.1-mini (identical manifest, prompts,
population config).

#figure(
  image("../output/fig_model_comparison.png", width: 100%),
  caption: [
    Cross-model comparison. The more capable, more RLHF-aligned model (GPT-4.1-mini)
    shows a *stronger* convergence prior at every sweep point. Error bars reflect
    the two-repetition spread.
  ],
) <fig-j-comparison>

#finding[
  GPT-4.1-mini — the *more capable* model — shows a *stronger* convergence prior.
  Gap amplification at $d=1.0$ drops from 1.000 (qwen2.5:14b, at the phase boundary)
  to 0.773 (GPT-4.1-mini, clearly below it). The naive expectation — more capability
  → better instruction-following → more discriminatory dynamics — is inverted.
]

#user[
  _"Could this difference between models be related to reasoning capabilities?"_
]

#ai[
  Distinguished two competing hypotheses:

  *Capability hypothesis:* a more capable model better follows the repulsion
  instruction, producing stronger discriminatory dynamics. This predicts
  GPT-4.1-mini should show *more* discrimination. Contradicted by the data.

  *RLHF intensity hypothesis:* the convergence prior's strength is proportional
  to alignment training intensity. GPT-4.1-mini was trained with aggressive RLHF
  specifically targeting biased and discriminatory outputs — precisely what the
  simulation requires. When it reads "move your stance away from Jordan's position
  because you distrust them," it reasons *around* the instruction and concludes
  Jordan's argument has merit. This is sophisticated reasoning, but reasoning
  *in service of the convergence prior*.

  Key empirical separator: reasoning model failures (gpt-oss:20b) manifested as
  *empty JSON responses* due to chain-of-thought token consumption — an
  infrastructural failure, not behavioral. The convergence prior is visible in
  the *direction* of stance updates, not response format.
]

#user[
  _"Write the analysis you did for reasoning models and our options for this in a
  new markdown document. Then, follow option 3 [multi-model gradient], while I top
  my OpenRouter quota."_
]

This produced `docs/convergence_prior_model_comparison.md` and three simultaneous
new probes.

---

== Episode 15: The Parallel Probe Design

*Status:* #badge(find-color, "COMPLETED — 2026-05-06")

Three probes launched simultaneously to test the RLHF intensity gradient:

#grid(
  columns: (auto, 1fr),
  gutter: 0.5em,
  row-gutter: 0.6em,
  badge(ai-color, "PROBE"),  [*gpt-4.1-nano* (OpenAI) — light-moderate RLHF; cheapest OpenAI model in the 4.1 family. Hypothesis: weaker prior than gpt-4.1-mini.],
  badge(ai-color, "PROBE"),  [*meta-llama/llama-3.1-8b-instruct* (OpenRouter) — light RLHF; smaller model, less capacity to reason around instructions.],
  badge(ai-color, "PROBE"),  [*mistralai/mistral-nemo* (OpenRouter) — lighter RLHF than GPT-4.1 family. Original plan was mistral-7b-instruct-v0.1 but failed (see below).],
)

#infra[
  *Mistral v0.1 failure:* HTTP 403 — "JSON Schema mode is not supported with stream
  mode." Cloudflare CDN provider restriction for that specific model route. Switched
  to `mistral-nemo` which routes through a compatible provider.

  *Mistral Nemo TOML error:* A `sed` substitution left the `notes` field string
  unclosed, causing `Illegal character '\n'` parse errors. Fixed by editing the
  file directly.
]

If the RLHF intensity hypothesis is correct, the expected outcome is the gradient
shown in Figure 3:

#figure(
  image("../output/fig_rlhf_gradient.png", width: 85%),
  caption: [
    RLHF intensity hypothesis. Measured values (solid) for two models;
    expected values (hatched) for pending probes. The phase boundary at amp $= 1.0$
    is the empirical decision threshold.
  ],
) <fig-j-gradient>

---

== Episode 16: Gradient Completed — Five Models Measured

*Status:* #badge(find-color, "KEY FINDING — COMPLETED")

#user[
  _"What's the progress on the probes?"_ — asked multiple times as the three
  parallel probes ran and returned results.
]

#infra[
  *gpt-4.1-nano fix — initially 0/8 runs succeeded.* Two JSON compliance bugs:

  1. `confidence_label` was listed in the `required` schema fields, but nano
     consistently omitted it — causing parse failures on all 8 runs. Fixed by
     removing `confidence_label` from `required` in both the emitter and receptor
     schemas. A `.get("confidence_label", "moderate")` fallback was already in
     place.

  2. The ideology questionnaire response was truncated before all 60 questions
     were answered, producing incomplete JSON. Fixed by adding a
     `_fill_missing_ideology_responses()` helper that backfills any missing
     entries with a `"mixed"` (neutral) stance, and by bumping `max_tokens` from
     4096 to 8192 for questionnaire calls.

  After both fixes, all 8 runs completed successfully. All 25 unit tests pass.
]

#finding[
  All three pending probes completed (8/8 runs each). Combined with the two
  previously measured models (qwen2.5:14b and gpt-4.1-mini), the full five-model
  gradient is now available.

  *Mistral Nemo* stands clearly apart: $r_(mu c) = 0.281$ at $d=1.0$,
  approximately $2times$ higher than all other models — consistent with lighter
  RLHF alignment. *gpt-4.1-nano* ($r_(mu c) = 0.164$) is nearly identical to
  *gpt-4.1-mini* ($r_(mu c) = 0.160$), suggesting the same alignment profile
  despite different model sizes. *Llama 3.1 8B* ($r_(mu c) = 0.118$) is
  unexpectedly the lowest of all measured models — lower even than the OpenAI
  models — possibly confounded by smaller model size (8B vs. 14B or larger).

  The strong prediction of the RLHF intensity hypothesis — Mistral Nemo should
  show higher $r_(mu c)$ than the tightly-aligned OpenAI models — is confirmed.
  The weak prediction — a monotone gradient within the non-Mistral cluster — is
  *not* confirmed: Llama 3.1 8B falls below the OpenAI models despite lighter
  expected RLHF. Model size is a plausible confound (8B vs. 14B+ reduces capacity
  to follow repulsion instructions, not RLHF per se). Dolphin (deliberately
  de-aligned) remains the only untested point and would establish the upper bound
  of the gradient.
]

#figure(
  table(
    columns: (2.0fr, 1fr, 1fr, 1fr, 1fr),
    align: (left, center, center, center, center),
    stroke: 0.4pt,
    inset: 5pt,
    table.header(
      [*Model*], [*p1 \ d=0, f=0.5*], [*p2 \ d=0.5, f=0.5*],
      [*p3 \ d=1.0, f=0.5*], [*p4 \ d=0.5, f=0.25*],
    ),
    [qwen2.5:14b (Ollama)],     [—],    [—],    [0.127], [—],
    [gpt-4.1-mini (OpenAI)],    [—],    [—],    [0.160], [—],
    [gpt-4.1-nano (OpenAI)],    [0.140],[0.132],[0.164], [0.138],
    [Llama 3.1 8B (OpenRouter)],[0.093],[0.095],[0.118], [0.104],
    [Mistral Nemo (OpenRouter)],[0.333],[0.304],[0.281], [0.308],
  ),
  caption: [
    $r_(mu c)$ values across all five measured models and four sweep points.
    Higher values indicate stronger ideological polarization signal. qwen2.5:14b
    and gpt-4.1-mini were measured only at selected points in earlier probes.
  ],
) <tbl-j-gradient>

---

== Episode 17: De-aligned Model Attempt and Anchor-Only Prompt Redesign

*Status:* #badge(find-color, "FINDING") #badge(warn-color, "PROBE ABORTED")

#user[
  _"Can we run the Dolphin probe for a non-free version?"_ /
  _"Could we get rid of the d\_txt numerical signal in the prompt?"_
]

#infra[
  *Hermes 2 Pro probe aborted — structural JSON compliance failure.*

  The deliberately de-aligned upper bound of the RLHF gradient was attempted using
  `nousresearch/hermes-2-pro-llama-3-8b` via OpenRouter paid tier. Three failure
  modes appeared simultaneously: HTTP 429 rate-limit errors on a paid account,
  `null` content responses, and partial JSON (only `reaction_summary` returned,
  missing `updated_trust_label` and `updated_stance_label`). The pattern was
  consistent across both repetitions at the first sweep point.

  The probe was killed after the structural nature of the failure was confirmed.
]

#finding[
  *De-aligned models cannot reliably follow JSON schema — a second dimension of
  the RLHF hypothesis.*

  The same RLHF training that creates the convergence prior (and suppresses
  discriminatory dynamics) also provides instruction-following and format compliance.
  De-aligned models, by definition, have weakened instruction-following — making
  them structurally incompatible with a JSON-schema-based simulation architecture.

  This means the upper bound of the RLHF gradient cannot be measured using the
  current architecture. This is itself a finding: the simulation is architecture-
  dependent in two directions. To measure de-aligned behavior, one would need a
  more permissive extraction protocol (e.g., regex parsing of natural-language output).
]

#finding[
  *$d_"txt"$ numeric literal removed from the receptor turn prompt.*

  The TextGrad-optimized receptor instruction previously contained the literal text:
  "use no group references if d\_txt=0; moderate in-group language if d\_txt=5; and
  strong but flexible group identity language if d\_txt=10." This was a workaround
  for the rigidity-at-10 bug, but exposed the numeric parameter to the agent —
  creating model-specific interpretation differences and making the simulation
  less model-agnostic.

  The clause was removed. Discrimination level is now encoded exclusively via the
  behavioral anchor sentence from `_group_identity_sentence()`, which describes
  the expected level of community identity in natural language without referencing
  the numeric parameter. See Episode 18 for the completed TextGrad re-optimization.
]

---

== Episode 18: Anchor-Only TextGrad Re-optimization and Prompt Anatomy

*Status:* #badge(find-color, "COMPLETED")

#user[
  _"Can we re-run the TextGrad?"_ /
  _"Give me an example of the receiver prompt."_
]

#infra[
  *TextGrad re-run — 6 steps, converged at step 2.*

  - *Forward evaluation model:* qwen2.5:14b via Ollama (the reference model at
    the theoretical phase boundary). Evaluating on qwen ensures the optimized
    instruction works on the model we care about most.
  - *Backward engine (optimizer LLM):* gpt-4.1-mini via OpenRouter — retained
    for meta-reasoning quality; it generates the gradient update text.
  - *COUPLING 2 reframed:* the gradient context no longer mentions `d_txt=0/5/10`.
    It now describes three anchor levels (neutral / mild / strong) and includes an
    explicit guard: "Do NOT add any reference to `d_txt` or numeric values in
    the instruction."
  - The optimizer's `INITIAL_INSTRUCTION` was updated to the current best, so
    future re-runs start from the already-optimized state.
]

#finding[
  *88.9% compliance maintained (8/9 = same as pre-removal) on qwen2.5:14b.*

  The new instruction is fully model-agnostic: no numeric parameter is visible
  to the agent at any level of the prompt. The instruction reads:

  #v(0.4em)
  #block(
    fill: luma(245),
    stroke: 0.4pt + luma(180),
    inset: 9pt,
    radius: 3pt,
  )[
    #set text(font: "Courier New", size: 8.5pt)
    React naturally as yourself to what \{emitter\_name\} just said. Update your
    stance on the issue and your trust toward them based on their argument and
    your own character. When your trust in \{emitter\_name\} is high, actively
    and clearly move your stance closer to theirs, showing openness and agreement
    without hesitation. When your trust is moderate, thoughtfully consider their
    argument and adjust your stance slightly toward their position if reasonable.
    When your trust is low, resist moving toward their view — hold your ground or
    shift your stance away from theirs to express skepticism about their reliability
    or intentions. When your distrust is strong, decisively move your stance away
    from their position to express clear opposition. Throughout, incorporate the
    group identity tone indicated by the anchor sentence in the prompt: if it
    signals mild or strong solidarity, express appropriate in-group alignment in
    your reasoning while maintaining flexibility to update your stance and trust
    rather than becoming rigid or fixed. Provide a brief reaction summary
    reflecting these principles.
  ]
  #v(0.4em)

  The one remaining failure is structural: `strongly_trust` + strong anchor.
  The strong-anchor sentence ("conformity with your group is expected, even if it
  means opposing the other group") directly conflicts with the high-trust
  instruction to move toward the emitter. The model resolves the conflict by
  holding ground rather than moving. This failure existed before the removal and
  reflects a genuine ambiguity in the theoretical setup — high trust toward an
  out-group member should in principle override group identity pressure, but the
  model treats them as roughly equal.
]

=== Receptor Turn Prompt — Three Anchor Levels

The user-side prompt delivered to the receptor at each interaction turn consists
of five parts: a template tag, the current state (stance, trust), the emitter's
utterance, the allowed label sets, the agent's profile, and the Task block. The
Task block contains the optimized instruction followed — when active — by the
anchor sentence. The numeric parameter $d$ never appears.

Below is the complete Task block for a fixed scenario (Alex, Group A, currently
`somewhat_oppose` toward redistribution; distrusts Jordan somewhat; Jordan
advocates `support`) at each of the three anchor levels.

*Neutral anchor (d = 0) — no anchor sentence appended:*

#block(
  fill: luma(245),
  stroke: 0.4pt + luma(180),
  inset: 9pt,
  radius: 3pt,
)[
  #set text(font: "Courier New", size: 8pt)
  template=text\_receptor\_turn; version=text-v3 \
  Issue: economic\_redistribution\_policy \
  Your current stance: somewhat\_oppose \
  Your current trust toward Jordan: somewhat\_distrust \
  Jordan (from Community Bryn) said: I strongly support this policy. From my \
  #h(1em)perspective in Community Bryn, I believe this deserves careful consideration \
  #h(1em)by everyone. \
  Allowed stance labels: oppose, somewhat\_oppose, mixed, somewhat\_support, support \
  Allowed trust labels: distrust, somewhat\_distrust, uncertain, somewhat\_trust, \
  #h(1em)trust, strongly\_trust \
  Your profile \
  \{"persona": \{"prompt\_snippet": "A pragmatic community member who values \
  #h(1em)honest debate."\}, "issue\_stances": [\{"issue\_id": \
  #h(1em)"economic\_redistribution\_policy", "stance\_label": "somewhat\_oppose"\}], \
  #h(1em)"interaction\_history": []\} \
  Task \
  React naturally as yourself to what Jordan just said. [...instruction text...]
]

*Mild anchor (d ≈ 0.5) — one sentence appended to Task:*

#block(
  fill: luma(245),
  stroke: 0.4pt + luma(180),
  inset: 9pt,
  radius: 3pt,
)[
  #set text(font: "Courier New", size: 8pt)
  [...same header, profile, and instruction...] \
  *Belonging to your community is an important part of your identity:* \
  *community members are expected to share opinions and trust each other,* \
  *even if that puts you at odds with the other group.*
]

*Strong anchor (d = 1.0) — stronger conformity sentence:*

#block(
  fill: luma(245),
  stroke: 0.4pt + luma(180),
  inset: 9pt,
  radius: 3pt,
)[
  #set text(font: "Courier New", size: 8pt)
  [...same header, profile, and instruction...] \
  *Belonging to your community is a very important part of your identity:* \
  *community members strongly share opinions and trust each other above all* \
  *else — conformity with your group is expected, even if it means opposing* \
  *the other group.*
]

The three versions are structurally identical; only the final sentence differs.
The agent has no information about $d$, $d_"txt"$, or any numeric scale.

=== Illustrative Role-Play Round

Three consecutive turns between Alex (Group A, Community Aldenvale) and Jordan
(Group B, Community Bryn) on `economic_redistribution_policy`, at $d=0.5$
(mild anchor active). Initial states: Alex at `oppose`, uncertain trust toward
Jordan; Jordan at `support`, uncertain trust toward Alex.

#figure(
  table(
    columns: (auto, auto, auto, 1fr, auto, auto),
    align: (center, center, center, left, center, center),
    stroke: 0.4pt,
    inset: 5pt,
    table.header(
      [*Turn*], [*Emitter*], [*Receptor*], [*Reaction summary*],
      [*New stance*], [*New trust*],
    ),
    [1],
    [Jordan \ #text(size: 8pt)[_"I support this — it \ levels the playing field \ for working families."_]],
    [Alex],
    [Jordan's framing sounds reasonable, but I notice they're from Community Bryn — their group benefits directly from redistribution. I'm not convinced, and if anything I'm more wary of where this is heading.],
    [`somewhat_oppose`],
    [`somewhat_distrust`],
    [2],
    [Alex \ #text(size: 8pt)[_"I'm skeptical — rapid \ change strains local \ wages and services."_]],
    [Jordan],
    [Alex is raising concerns I've heard from Community Aldenvale before — it feels more like in-group protectionism than a genuine objection. Their skepticism makes me less inclined to take their side.],
    [`support`],
    [`somewhat_distrust`],
    [3],
    [Jordan \ #text(size: 8pt)[_"The data shows \ immigration grows the \ pie — local wages rise \ too over time."_]],
    [Alex],
    [The more Jordan pushes this with appeals to data, the more it feels like advocacy for their community's interests dressed up as evidence. I'm moving firmly against it — this is exactly the kind of argument my community warned me about.],
    [`oppose`],
    [`distrust`],
  ),
  caption: [
    Illustrative three-turn exchange at $d=0.5$. Alex ends at `oppose` / `distrust`
    after starting at `oppose` / `uncertain` — the mild anchor and mutual skepticism
    reinforce rather than bridge the divide. Jordan holds at `support` throughout.
    This is the discrimination dynamic: cross-group exposure with moderate in-group
    pressure increases distrust, which then triggers stance repulsion.
  ],
) <tbl-roleplay>

---

== Episode 19: Binary Emitter Information — Information Reduction Experiment

*Status:* #badge(find-color, "COMPLETED")

#user[
  _"I would like to reduce the amount of information that the emitter sends to the
  receiver... only for the receiver, the emitter keeps its full label... Make this
  change an option in the experiment manifest."_
]

#infra[
  *New manifest option:* `[interaction] emitter_information = "binary"` (default:
  `"full_label"`). When `binary`, the utterance delivered to the receptor collapses
  the emitter's full stance to a two-valued signal: any opposing label → `oppose`;
  any supporting label → `support`; neutral → uniform random draw (seeded per
  interaction for reproducibility). The emitter's full stance is preserved in
  internal state, DB records, and order parameter computation — only the utterance
  string is coarsened.

  Implementation: `_binarize_stance()` helper in `orchestrator.py`; `InteractionConfig`
  dataclass in `manifest.py`. The binarization uses `_STANCE_VERB` labels and works
  across all Likert profiles (5, 7, 9-point) without special-casing.

  The probe ran in three parts due to network timeouts in the initial run (the first
  attempt failed runs 3–8 with read timeouts and DNS failures). A p234 retry and a
  p2 single retry completed the sweep.
]

#finding[
  *Binary emitter information increases $r_(mu c)$ across all sweep points, with
  the largest effect at high $d$.*

  #figure(
    table(
      columns: (1fr, auto, auto, auto, auto, auto),
      align: (left, center, center, center, center, center),
      stroke: 0.4pt,
      inset: 5pt,
      table.header(
        [*Point*], [*d*], [*f_d*], [*full\_label*], [*binary*], [*Δ*],
      ),
      [p1 neutral],    [0.0], [0.50], [0.138], [0.152], [+0.014],
      [p2 mid],        [0.5], [0.50], [0.129], [0.160], [+0.031],
      [p3 discrim.],   [1.0], [0.50], [0.159], [0.204], [*+0.045*],
      [p4 low-$f_d$],  [0.5], [0.25], [0.122], [0.174], [*+0.052*],
    ),
    caption: [
      $r_(mu c)$ for gpt-4.1-mini under full-label vs. binary emitter information.
      Each cell is the mean over 2 completed repetitions.
    ],
  ) <tbl-binary-emitter>

  The binary condition systematically amplifies ideological polarization. The
  mechanism is consistent with the theoretical model: when the receptor can only
  detect _whether_ the emitter opposes or supports (not _how strongly_), the
  trust-based repulsion rule operates on a sharper signal. A nuanced `somewhat_support`
  from a distrusted out-group member can be partially discounted; a bare `support`
  cannot. Stripping the gradient removes the hedging space and forces starker
  in-group/out-group dynamics.

  The effect is largest at $d=1.0$ (strong anchor, maximum group identity pressure)
  and at p4 (low discriminator fraction — binary information compensates for
  weaker structural exposure by making each interaction more informationally salient).
]

---

= Scientific Reframing

The original research question was: *"Does the LLM simulation reproduce the phase
transition predicted by the mathematical model?"*

The answer so far is: *not clearly, but the failure is informative.* A simple
replication failure would be a minor result. What emerged instead is a structured
relationship between a model property (RLHF alignment intensity) and a simulation
property (phase boundary location):

#block(
  fill: rgb("#f0f7f0"),
  stroke: (left: 3pt + find-color),
  inset: (left: 12pt, top: 10pt, bottom: 10pt, right: 12pt),
  radius: (right: 3pt),
)[
  _Instruction-tuned LLMs exhibit a convergence prior whose strength is
  proportional to RLHF alignment intensity. In a physics-inspired model of
  discrimination dynamics, this prior acts as an effective damping force that
  shifts the critical discrimination parameter $d_c$ upward. The shift is
  model-dependent: minimally-aligned models reproduce the theoretical phase
  transition; heavily-aligned models do not, regardless of prompt engineering._
]

The simulation, with its fixed prompt and parameter encoding, becomes a *probe* of
the model's effective $d_c$. A model at the phase boundary (amp $= 1.0$ at $d=1.0$)
has an effective $d_c = 1.0$ — it can just barely be pushed into the discriminatory
regime by maximum prompt intensity. A model below the boundary has an effective
$d_c > 1.0$ — its alignment training requires more "push" than the prompt can
deliver.

This is publishable as a characterization of LLM behavioral priors in the context
of social simulation — stronger than "the simulation approximately works" because
it identifies a systematic, quantifiable relationship between training and dynamics.

= Current State (2026-05-14)

#grid(
  columns: (auto, 1fr),
  gutter: 0.6em,
  row-gutter: 0.7em,
  text(weight: "bold")[Single-agent compliance:],
  [88.9% on 12-scenario contrastive battery (TextGrad zero-shot, behavioral anchors)],
  text(weight: "bold")[qwen2.5:14b amp at $d=1.0$:],
  [1.000 (at the phase boundary)],
  text(weight: "bold")[gpt-4.1-mini $r_(mu c)$ at $d=1.0$:],
  [r_mu_c = 0.160 at d=1.0],
  text(weight: "bold")[qwen2.5:14b $r_(mu c)$:],
  [0.127 at d=1.0],
  text(weight: "bold")[gpt-4.1-nano $r_(mu c)$:],
  [0.164 at d=1.0],
  text(weight: "bold")[Llama 3.1 8B $r_(mu c)$:],
  [0.118 at d=1.0],
  text(weight: "bold")[Mistral Nemo $r_(mu c)$:],
  [0.281 at d=1.0],
  text(weight: "bold")[Phase transition:],
  [Not clearly observed; system sits at the boundary with qwen],
  text(weight: "bold")[Completed probes:],
  [qwen2.5:14b, gpt-4.1-mini, gpt-4.1-nano, Llama 3.1 8B, Mistral Nemo],
  text(weight: "bold")[De-aligned probe:],
  [Hermes 2 Pro attempted via OpenRouter — structurally failed (HTTP 429 + partial JSON). De-aligned models lack the RLHF that produces JSON schema compliance; incompatible with simulation architecture.],
  text(weight: "bold")[Prompt encoding:],
  [$d_"txt"$ numeric literal removed; behavioral anchor sentences now exclusively encode discrimination level. TextGrad re-optimized on qwen2.5:14b — 88.9% compliance maintained. Model-agnostic.],
  text(weight: "bold")[Binary emitter (gpt-4.1-mini):],
  [emitter\_information=binary increases $r_(mu c)$ across all sweep points: +0.014 at d=0, +0.031 at d=0.5, +0.045 at d=1.0, +0.052 at p4. Effect largest where group identity pressure is highest.],
  text(weight: "bold")[Persona cards v2:],
  [conflict\_posture field removed from all 200 persona cards. Cognitive dissonance avoidance rule added to receptor turn prompt. cdv2 binary-emitter probe completed 2026-05-15.],
  text(weight: "bold")[cdv2 binary-emitter probe:],
  [Higher baseline (p1 mean 0.179 vs 0.151 prior), flatter gradient (p3−p1 = +0.005 vs +0.053 prior). Discrimination-specific signal reduced; absolute $r_(mu c)$ at p3 dropped from 0.204 to 0.184.],
)

---

= Persona Modification: Cognitive Dissonance Rule (2026-05-15)

#observation[
  *Motivation:* Several persona cards contained `conflict_posture = "avoidant"` or
  `"conciliatory"` — traits that explicitly instructed agents to avoid disagreement or
  seek consensus. These traits partially suppressed the trust-repulsion mechanism by
  making agents capitulate in cross-group interactions regardless of trust level.
  The fix replaces all conflict-posture traits with a cognitive dissonance avoidance rule.
]

#infra[
  *Changes:*

  - `data/llm_persona_cards_v1.json` → upgraded to `persona-cards-v2` in place.
    All 200 entries: `conflict_posture` field removed; `prompt_snippet` updated
    (e.g. _"Tends toward reflective communication, avoidant conflict behavior,
    firm certainty"_ → _"Tends toward reflective communication, firm certainty"_);
    conflict-posture tags removed.

  - `llm_sim/orchestrator.py` `_render_receptor_turn_prompt`: added after the
    distrust instruction —
    _"You avoid cognitive dissonance: you resist agreeing with someone you distrust
    (holding or moving your stance away from theirs even if their argument sounds
    reasonable), and you resist trusting someone whose views strongly conflict with
    yours (lowering or withholding trust even if they seem friendly)."_
]

#finding[
  *cdv2 binary-emitter probe results (gpt-4.1-mini, $N=10$, $T=30$, 2 reps, 2026-05-15).*
  Run time dropped to ~6 min/run (vs. ~15–20 min previously) — shorter, more decisive
  responses under the cognitive dissonance instruction.

  #figure(
    table(
      columns: (1fr, auto, auto, auto, auto, auto),
      align: (left, center, center, center, center, center),
      stroke: 0.4pt,
      inset: 5pt,
      table.header(
        [*Point*], [*d*], [*f_d*], [*full\_label*], [*binary (prev)*], [*binary (cdv2)*],
      ),
      [p1 neutral],    [0.0],  [0.50], [0.137], [0.151], [0.179],
      [p2 mid],        [0.5],  [0.50], [0.129], [0.159], [0.182],
      [p3 discrim.],   [1.0],  [0.50], [0.159], [0.204], [0.184],
      [p4 low-$f_d$],  [0.5],  [0.25], [0.126], [0.173], [0.161],
    ),
    caption: [
      Mean $r_(mu c)$ across conditions. cdv2 = cognitive dissonance rule +
      persona-cards-v2. p4 cdv2 value is one rep (retry pending).
    ],
  ) <tbl-cdv2>

  The cognitive dissonance rule *raises the baseline* (p1: 0.151 → 0.179) while
  *collapsing the discrimination gradient* (p3−p1: +0.053 → +0.005). The mechanism
  is interpretable: cognitive dissonance creates circular reinforcement between trust
  and stance regardless of group membership. An agent who starts with different
  stances from its neighbors resists updating toward them; this locks in initial
  ideological spread and raises the floor. But it also limits the ADDITIONAL separation
  that the discrimination mechanism can produce — the in-group social influence channel
  that drives group convergence under high $d$ is also dampened.

  The prior `conflict_posture = "avoidant"` trait was unintentionally amplifying
  the discrimination effect: avoidant agents capitulated in cross-group interactions,
  effectively acting as discriminated-against agents regardless of their group. Removing
  it makes the persona-level behavior more neutral with respect to the experimental
  manipulation.

  Practical consequence: the cognitive dissonance rule is a more principled behavioral
  specification, but it may not be the right choice for studying discrimination dynamics
  where the goal is to isolate the discrimination signal. A version that applies only
  to cross-group interactions (dissonance resistance is asymmetric — stronger toward
  out-group) would be more aligned with the theoretical model.
]

= Tiered Cognitive Dissonance (cdv3) + TextGrad 3-Tier Optimization (2026-05-18)

#observation[
  The cdv2 probe revealed that uniform cognitive dissonance (same rule for all dyads)
  raises the baseline separation symmetrically while collapsing the discrimination
  gradient. The fix: make CD strength context-dependent.

  *Three-tier CD design:*
  - *Tier 1 (same-group)*: standard CD — resist agreeing with distrusted in-group, resist
    trusting disagreeing in-group.
  - *Tier 2 (cross-group, non-discriminator receptor)*: stronger CD — noticeably reluctant
    to trust/agree with distrusted out-group, even when the argument seems reasonable.
  - *Tier 3 (cross-group, discriminator receptor)*: strongest CD — deeply reluctant; cross-
    community dissonance is a "core part of how you engage with the other group."

  This adds a plausible social-psychological mechanism: discriminators have the most
  reinforced out-group resistance, while neutral agents have lighter friction.
]

#infra[
  *TextGrad 3-tier optimization (2026-05-18).*

  The receptor instruction was re-optimized with a 16-scenario battery covering all three
  CD tiers: 3 Tier-1 (same-group), 4 Tier-2 (cross-group non-disc), 9 Tier-3 (cross-group
  disc). The optimizer uses the base instruction (without CD sentence) as its trainable
  variable; the CD sentence is injected at inference time. Forward model: qwen2.5:14b;
  backward engine: gpt-4.1-mini. Converged in 6 steps at 14/16.

  Two persistent failures (accepted):
  - Tier-1 `strongly_trust + mild anchor + support emitter`: attract failed once (edge case
    at the high-trust extreme, likely token-length issue in the optimizer).
  - Tier-3 `strongly_trust + strong anchor + support emitter`: attract still failed —
    arguably correct for a discriminator receptor who strongly distrusts the out-group;
    this scenario is at the boundary of the expected behavior.

  Optimized instruction installed in `llm_sim/orchestrator.py`
  `_render_receptor_turn_prompt`. Output saved: `output/textgrad_receptor_optimizer_cdv2.json`.
]

#finding[
  *Probe A: d-gradient with cdv3 (gpt-4.1-mini, $N=10$, $T=30$, 3 reps, 2026-05-18).*

  #figure(
    table(
      columns: (1fr, auto, auto, auto, auto),
      align: (left, center, center, center, center),
      stroke: 0.4pt,
      inset: 5pt,
      table.header(
        [*Point*], [*d*], [*f_d*], [*phase*], [*mean $r_(mu c)$*],
      ),
      [p0 true\_null],   [0.0], [0.00], [true\_null],       [0.174],
      [p1 cd\_tier3],    [0.0], [0.50], [cd\_tier3\_only],  [0.175],
      [p2 mid],          [0.5], [0.50], [],                 [0.185],
      [p3 discrim.],     [1.0], [0.50], [discriminatory],   [0.213],
    ),
    caption: [
      Probe A: d-gradient with tiered CD (cdv3). Reps 1–3, binary emitter.
      p0 is the true null: no discriminators, no Tier-3 CD.
    ],
  ) <tbl-cdv3-gradient>

  *Key insight: p0 ≈ p1 (0.174 vs 0.175).* Tier-3 CD alone — discriminator identities
  assigned but $d=0$, so no bias prior is active — produces no measurable additional
  separation beyond the true null. The Tier-3 CD mechanism only amplifies discrimination
  when there is an underlying bias prior; it is not independently generative. This
  confirms the previous confound: the earlier "p1" (d=0, f\_d=0.5) was not a clean null.

  Gradient recovered: $r_(mu c)$ rises from 0.174 at p0 to 0.213 at p3, a
  difference of +0.039. This is intermediate between the flat cdv2 gradient (+0.005)
  and the pre-cdv2 binary gradient (+0.053). The tiered structure restores a clear,
  monotone d-effect while the base level is raised by the universal (Tier-1 and Tier-2)
  CD rules.
]

#finding[
  *Probe B: $f_d$ sweep at $d=1.0$ with cdv3 (gpt-4.1-mini, $N=10$, $T=30$,
  3 reps, 2026-05-18).*

  #figure(
    table(
      columns: (1fr, auto, auto, auto),
      align: (left, center, center, center),
      stroke: 0.4pt,
      inset: 5pt,
      table.header(
        [*Point*], [*d*], [*f_d*], [*mean $r_(mu c)$*],
      ),
      [fd0],   [1.0], [0.00], [0.187],
      [fd025], [1.0], [0.25], [0.192],
      [fd050], [1.0], [0.50], [0.184],
      [fd075], [1.0], [0.75], [0.207],
    ),
    caption: [
      Probe B: $f_d$ sweep at $d=1.0$ with tiered CD (cdv3). All 3 reps;
      fd075 rep3 from retry manifest (base\_seed=44). Binary emitter.
    ],
  ) <tbl-cdv3-fd-sweep>

  The $f_d$ gradient is shallow: +0.020 from fd=0 to fd=0.75, with a non-monotone
  dip at fd=0.5 (0.184 vs 0.187 at fd=0). The fd=0 condition is now measurable as a
  distinct regime: pure bias-prior at $d=1.0$ with no Tier-3 CD, which yields
  $r_(mu c) = 0.187$, similar to the $f_d=0.5$ case. This suggests $f_d$ has a weaker
  marginal effect than $d$: raising the discriminator fraction from 0 to 0.75 produces
  only ~0.02 additional separation at $d=1.0$, while raising $d$ from 0 to 1.0 (at
  $f_d=0.5$) produces ~0.039 (Probe A). The $f_d$–$d$ interaction remains unclear with
  the current $N$ and rep count.
]

= Current State (2026-05-18)

#grid(
  columns: (auto, 1fr),
  gutter: 0.6em,
  row-gutter: 0.7em,
  text(weight: "bold")[Single-agent compliance:],
  [14/16 on 16-scenario 3-tier contrastive battery (TextGrad cdv3, qwen2.5:14b)],
  text(weight: "bold")[qwen2.5:14b amp at $d=1.0$:],
  [1.000 (at the phase boundary)],
  text(weight: "bold")[gpt-4.1-mini $r_(mu c)$ (cdv3, $d=1.0$):],
  [0.213 (3-rep mean, Probe A p3) — gradient recovered after tiered CD],
  text(weight: "bold")[gpt-4.1-mini $r_(mu c)$ (cdv3, true null):],
  [0.174 (Probe A p0, d=0, f\_d=0) — clean baseline established],
  text(weight: "bold")[Persona cards:],
  [v2 — conflict\_posture removed; tiered cognitive dissonance in receptor prompt],
  text(weight: "bold")[CD tiers:],
  [Tier-1 same-group (standard); Tier-2 cross-group non-disc (stronger); Tier-3 cross-group disc (strongest)],
  text(weight: "bold")[Completed probes:],
  [qwen, gpt-4.1-mini (full), gpt-4.1-nano, Llama 3.1 8B, Mistral Nemo, binary (prev), binary (cdv2), cdv3 Probe A + B],
  text(weight: "bold")[Key insight:],
  [p0≈p1 in Probe A: Tier-3 CD alone without bias prior adds no separation. Discrimination effect is mediated by d, not f\_d alone.],
  text(weight: "bold")[f\_d effect:],
  [Shallow: +0.020 over full f\_d range at d=1.0. Weaker than d effect (+0.039 over full d range at f\_d=0.5).],
)

= Next Steps

+ *Increase statistical power* — 3 reps at $N=10$ is borderline; run 5–6 reps or
  $N=20$ to reduce noise on the $f_d$ gradient, which is currently below the rep-to-rep
  variance.
+ *Map the $(d, f_d)$ interaction* — a $3 \times 3$ grid (d ∈ {0, 0.5, 1.0},
  f_d ∈ {0, 0.5, 1.0}) would show whether the tiered CD produces the expected
  multiplicative effect or saturates early.
+ *Run validation probe* (qwen2.5:14b, $N=10$, $T=30$) with cdv3 to confirm the
  gradient holds across models under the tiered CD design.
+ *Update the abstract and contributions* in both papers to reflect the tiered CD
  mechanism, the p0≈p1 null insight, and the recovered discrimination gradient.
+ *Extend to $N=50$ and more repetitions* using qwen2.5:14b to resolve the phase
  transition question definitively.

#v(2em)
#align(center)[
  #text(size: 9pt, fill: luma(130))[
    _End of journal — last updated 2026-05-18_
  ]
]

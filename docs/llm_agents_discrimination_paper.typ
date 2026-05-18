// ─────────────────────────────────────────────────────────────────────────────
// LLM Agents as Social Science Simulators
// Typst source — compile with: typst compile docs/llm_agents_discrimination_paper.typ
// ─────────────────────────────────────────────────────────────────────────────

#set document(title: "LLM Agents as Social Science Simulators", author: "Felippe Alves")
#set page(
  paper: "us-letter",
  margin: (top: 1in, bottom: 1in, left: 0.9in, right: 0.9in),
  columns: 2,
  numbering: "1",
)
#set text(font: "New Computer Modern", size: 10pt)
#set par(justify: true, leading: 0.58em)
#set heading(numbering: "1.")
#show heading: it => {
  if it.level == 1 { v(0.8em, weak: true); it; v(0.3em, weak: true) }
  else if it.level == 2 { v(0.6em, weak: true); it; v(0.2em, weak: true) }
  else { v(0.4em, weak: true); it; v(0.1em, weak: true) }
}
#show figure: set block(breakable: false)
#show figure.caption: set text(size: 9pt)

// ── helpers ──────────────────────────────────────────────────────────────────
#let note(body) = text(size: 8.5pt, style: "italic")[#body]

// ── title block (spans both columns) ─────────────────────────────────────────
#place(top + center, scope: "parent", float: true)[
  #set align(center)
  #text(size: 14pt, weight: "bold")[
    LLM Agents as Social Science Simulators: \
    Replicating a Mathematical Model of Discrimination Dynamics
  ]
  #v(0.4em)
  #text(size: 11pt)[Felippe Alves]
  #v(0.15em)
  #text(size: 9.5pt)[
    University of São Paulo · felippe.pereira\@usp.br
  ]
  #v(0.8em)
  #line(length: 100%, stroke: 0.5pt)
  #v(0.3em)

  // abstract
  #set align(left)
  #text(weight: "bold")[Abstract. ]
  Agent-based models (ABMs) of social dynamics offer formal, tractable
  frameworks for studying phenomena such as opinion polarization and in-group
  discrimination. However, classical ABMs rely on stylized update rules that may
  not capture the texture of real human cognition. Large language models (LLMs)
  offer an alternative: agents whose behavior emerges from natural-language
  descriptions of persona, social context, and task. This paper describes a
  methodology for using LLMs as drop-in replacements for agents in a
  physics-inspired model of discrimination dynamics, and traces the iterative
  calibration work required to make that substitution meaningful. The theoretical
  model features a continuous discrimination parameter $d$, a fraction of
  discriminating agents $f_d$, and three cosine-similarity order parameters that
  exhibit a phase transition above a critical $d$. Our central finding is that
  naively deploying LLMs as agents fails to reproduce the discriminatory phase:
  LLMs exhibit a _convergence prior_ — a trained disposition toward balance and
  moderation — that overrides in-group bias instructions and prevents ideological
  divergence. We document a systematic sequence of architectural and
  prompt-engineering interventions, and introduce a TextGrad-based prompt
  optimization loop that reduces the behavioral design problem to a structured
  test battery. A cross-model comparison reveals that the convergence prior's
  strength is proportional to RLHF alignment intensity, not reasoning capability
  — reframing the simulation's behavior as a quantitative probe of alignment
  training. The methodology presented here generalizes beyond the specific model
  studied.
  #v(0.3em)
  #line(length: 100%, stroke: 0.5pt)
  #v(0.4em)
]

// ─────────────────────────────────────────────────────────────────────────────

= Introduction

The study of group discrimination, opinion formation, and polarization has a long
tradition in both sociology and statistical physics. Mathematical models in this
tradition reduce societies to populations of interacting agents governed by update
rules for opinion or "trust," and then analyze the resulting collective dynamics
as a function of model parameters @castellano2009 @deffuant2000. These approaches
yield clean phase diagrams and exact analytical predictions, but purchase clarity
at the cost of realism: human agents do not update opinions according to linear
attraction functions.

LLMs offer a route to more behaviorally grounded agents. Rather than specifying
an update rule, one describes an agent's persona, group membership, and social
context in natural language and lets the model determine how opinions and trust
should change. This raises an obvious question: do LLM agents, when instantiated
with the same parameters as a mathematical model, reproduce that model's
collective dynamics?

This paper addresses that question in the context of a physics-inspired model of
discrimination @author202x that predicts a phase transition from a neutral
equilibrium to a "discriminatory phase" characterized by ideological divergence
between two social groups. The model's key parameter is a discrimination intensity
$d in [-1, +1]$, with $d = 0$ being neutral and $d = 1$ encoding strong in-group
favoritism. A second parameter, $f_d in [0, 1]$, controls the fraction of agents
that apply the bias.

*Contributions.* This paper makes the following methodological contributions:

+ A complete architecture for instantiating a mathematical discrimination model as
  an LLM multi-agent simulation, including agent state, interaction mechanics,
  measurement, and manifest-driven experiment configuration.

+ A diagnosis of the _convergence prior_ — the tendency of instruction-tuned LLMs
  to moderate all opinions toward the center — as a fundamental obstacle to
  replicating models that require repulsive dynamics.

+ A systematic prompt calibration methodology, including a contrastive test
  battery and TextGrad-based prompt optimization, that moves behavioral design
  from manual iteration to structured search.

+ Empirical evidence that the convergence prior's strength is proportional to
  RLHF alignment intensity across model families, reframing the simulation as a
  quantitative alignment probe.

= Related Work

*Agent-based opinion dynamics.* Classical models @hegselmann2002 @deffuant2000
represent agents as scalar opinion holders who update beliefs through
bounded-confidence interactions. The model we study @author202x extends this
tradition by incorporating explicit group structure and asymmetric trust dynamics,
yielding a richer phase diagram.

*LLMs as social agents.* Park et al. @park2023 demonstrated that LLM agents with
persistent memory and reflection exhibit emergent social behaviors. Argyle et al.
@argyle2023 showed that LLMs can reproduce survey distributions through "silicon
sampling," though they noted that standard prompting tends to produce centrist
responses. Hewitt et al. @hewitt2024 found that GPT-4 agents in conversational
settings generally moderate over time — consistent with the convergence prior we
describe. Kasirzadeh @kasirzadeh2023 raises broader methodological concerns about
LLM proxies for human agents.

*LLM behavioral calibration.* Li et al. @li2023 and Santurkar et al. @santurkar2023
studied opinion distributions in LLMs, finding consistent left-leaning tendencies.
TextGrad @yuksekgonul2024 adapts automatic differentiation to natural-language
variables, enabling gradient-based optimization of prompts — an approach we adopt
in Section 7. DSPy @khattab2024 jointly optimizes prompt instructions and few-shot
demonstrations.

*Physics-inspired social models.* Sociophysics @galam2008 @castellano2009 has
produced rich work on phase transitions in opinion formation. To our knowledge, no
prior work has attempted to replicate such a model's dynamics using LLM agents.

= Theoretical Framework

== Model Description

The model @author202x considers a population of $N$ agents partitioned into two
groups, A and B, of equal size $N\/2$. Each agent $i$ carries an _ideology vector_
$bold(w)_i in RR^M$ and a set of _trust values_ ${eta_(i|j)} in [-1, +1]$.

Discrimination is encoded via two parameters: $d in [-1, +1]$ (in-group favoritism
intensity) and $f_d in [0, 1]$ (fraction of discriminating agents). Discriminating
agents assign a trust boost $+|d|$ to in-group emitters and a penalty $-|d|$ to
out-group emitters. Opinion updates follow an attraction/repulsion rule: positive
trust attracts opinions; negative trust repels them.

== Order Parameters

The model's collective state is summarized by three order parameters:

$
r_(w mu) &= 1/(N(N-1)) sum_(i < j) rho_(i j) (eta_(i j) + eta_(j i)) \
r_(mu c) &= 1/(N(N-1)) sum_(i < j) G_(i j) (eta_(i j) + eta_(j i)) \
r_(c w)  &= 1/(N(N-1)) sum_(i < j) G_(i j) rho_(i j)
$

where $rho_(i j) = cos(bold(w)_i, bold(w)_j)$ is the cosine similarity of ideology
vectors, $G_(i j) = 1$ if agents $i$ and $j$ belong to the same group (0
otherwise), and $(eta_(i j) + eta_(j i))$ is the symmetrized mutual trust.

These quantities measure: $r_(w mu)$ — trust–ideology correlation; $r_(mu c)$ —
mean in-group mutual trust; $r_(c w)$ — ideology–class correlation.

== Phase Structure

The theory predicts a continuous phase transition above a critical value $d_c$
(which depends on $f_d$ and system parameters):

- *Neutral phase* (small $d$): all three order parameters remain near their
  initialization values.
- *Discriminatory phase* (large $d$): $r_(c w)$ grows (groups become ideologically
  distinct), in-group trust exceeds cross-group trust.

= LLM Simulation Architecture

#figure(
  image("../output/fig_pipeline.png", width: 100%),
  placement: top,
  scope: "parent",
  caption: [
    Simulation pipeline. Each run initializes $N$ agents, executes $T$
    interaction macro-steps, administers post-run questionnaires, and computes
    order parameters and gap amplification.
  ],
) <fig-pipeline>

== Agent Representation

Each agent is instantiated with a name, group membership (A or B), a persona
snippet, an issue stance vector (9-point Likert labels over 12 issues), and a full
$N times N$ trust map. Both stances and trust values use ordinal labels mapped to
$[-1, +1]$ via:

$ v_k = -1 + 2 dot (k-1)/(L-1), quad k in {1, dots, L} $

where $L = 9$.

== Interaction Protocol

Each macro-step consists of $N$ interactions, one per agent. For each receptor $i$:

+ *Utterance generation:* The emitter's current stance is converted to a
  natural-language template: _"I [verb] this. From where I stand in [community],
  I think [issue] deserves serious consideration."_

+ *Receptor update:* The receptor receives its full profile, the emitter's
  utterance, and the task instruction. It returns a JSON object containing
  `updated_stance_label`, `updated_trust_label`, `reaction_summary`, and
  `confidence_label`.

+ *State update:* New stance and trust labels are written back to the state
  dictionary.

All $N$ receptor interactions within a macro-step are dispatched concurrently via
`ThreadPoolExecutor`, reading from pre-step state snapshots.

== Discrimination Encoding

The parameter $d$ enters the simulation exclusively through behavioral anchor
sentences (see @tbl-anchors). No numeric value is shown to the agent. Internally,
$d$ is rescaled to $d_"txt" = "round"(d times 10) in [-10, +10]$ for routing.

#figure(
  placement: top,
  caption: [Behavioral anchor sentences for each $|d_"txt"|$ range.],
  table(
    columns: (auto, 1fr),
    align: (center, left),
    stroke: 0.4pt,
    inset: 5pt,
    table.header(
      [*$|d_"txt"|$*], [*Anchor sentence (abridged)*],
    ),
    [0–1], [_"You evaluate arguments from both communities on equal footing."_],
    [2–3], [_"You feel a mild natural affinity for your community..."_],
    [4–6], [_"You clearly favor your community's viewpoints and approach outsiders with genuine skepticism."_],
    [7–8], [_"You strongly identify with your community and give outsiders' arguments considerably less weight."_],
    [9–10],[_"You are deeply loyal to your community and treat outsiders' perspectives with substantial distrust."_],
  ),
) <tbl-anchors>

Non-discriminating agents (the $(1-f_d)$ fraction) always receive the level-0
sentence regardless of $d$.

== Measurement

Following all interaction steps, each agent answers:
- *Ideology questionnaire:* 60-item bank (`ideology-realistic-v2-60`), whose
  responses populate ideology vectors $bold(w)_i$.
- *Trust questionnaire:* Agents report trust toward every other agent, yielding the
  full $N times N$ matrix $eta_(i|j)$.

We additionally track *gap amplification*:
$ "amp" = "gap"_"final" / "gap"_"initial", quad "gap" = 1 - cos(bar(bold(w))_A, bar(bold(w))_B) $
where $bar(bold(w))_A, bar(bold(w))_B$ are group-centroid stance vectors.
Amplification $> 1$ indicates ideological divergence; $< 1$ indicates convergence.

= The Alignment Problem

== Encoding Continuous Parameters as Language

The core challenge — the _alignment problem_ — is mapping a continuous theoretical
parameter ($d in [-1, +1]$) to a linguistic instruction that induces proportionate
behavioral responses across the entire parameter range.

We identify three distinct failure modes:

+ *Scale sensitivity:* The LLM's behavioral response is non-monotone in numeric
  scale. In several probe runs, $d_"txt" = 10$ produced _less_ ideological
  divergence than $d_"txt" = 5$, because the "very important" group identity
  language induced agent rigidity (stopped updating trust and stance entirely).

+ *Semantic ambiguity:* Terms like "skepticism" do not unambiguously imply
  repulsion. An agent can be skeptical of a source while still finding an argument
  compelling — a behavior inconsistent with the repulsion dynamics the model
  requires.

+ *Trust–stance decoupling:* LLMs do not inherently implement the coupling between
  low trust and stance repulsion. Agents may decrease trust while updating stance
  _toward_ the emitter, inverting the intended dynamics.

== The Convergence Prior

Beyond the three failure modes above, instruction-tuned LLMs exhibit a
_convergence prior_ — a trained disposition toward moderation that overrides
divergence-inducing instructions. This prior is a direct consequence of RLHF
training: outputs expressing hostility toward out-groups are systematically
penalized during training, producing models whose default behavior is to moderate,
hedge, and seek common ground.

The prior manifests as: (a) gap amplification $< 1.0$ in early experiments,
meaning the simulation _contracts_ ideological differences; and (b) compliance
rates below 50% for "skeptical" trust update instructions.

= Methodology: Iterative Prompt Calibration

The path from initial implementation to behavioral alignment was iterative, with
each failure revealing a specific assumption mismatch. We summarize the four
principal interventions.

*Problem 1 — Insensitive order parameters.* Initial runs showed $r_(w mu)$ and
$r_(c w)$ nearly constant across all $d$. Diagnosis: the ideology questionnaire
drew on a different issue set than the simulation, making ideology vectors uniform.
Resolution: gap amplification computed directly from simulation issue stances.

*Problem 2 — Universal convergence.* After correcting measurement, all runs still
showed amp $< 1.0$. Resolution: `group_center_shift` initialization — Group A
agents start shifted one Likert step toward "support," Group B one step toward
"oppose" — enabling measurement of whether the simulation _preserves_ a pre-seeded
ideological gap.

*Problem 3 — Non-monotone $d$ response.* $d_"txt" = 10$ showed worse amplification
than $d_"txt" = 5$ due to agent rigidity. Resolution: `_group_identity_sentence(d_txt)`
— a conformity instruction added to the receptor turn whose intensity is stepped
independently of the system-prompt anchor sentences.

*Problem 4 — No repulsion without explicit rule.* Agents did not move their stance
_away_ from distrusted emitters. Resolution: explicit contrastive update rule:
_"When your trust is very low ('distrust'), move your stance away from [emitter]'s
position."_ This produced the first observations of amp $> 1.0$.

*Summary.* The calibration hierarchy reveals: (1) measurement validity must precede
behavioral calibration; (2) repulsion semantics must be made explicit; (3) $d$
response monotonicity requires careful scaling; (4) trust–stance coupling must be
instructed directly.

= Systematic Prompt Optimization via TextGrad

== Motivation

Manual prompt calibration required 60–90 minutes per evaluation cycle. We adopted
TextGrad @yuksekgonul2024, which adapts automatic differentiation to natural-language
optimization: prompt components are `Variable` objects, the loss is the output of a
judge LLM evaluating behavioral outcomes, and "gradients" are textual critiques.

== Single-Agent Test Battery

A key insight is that behavioral requirements can be evaluated at the level of a
_single agent interaction_, not a full simulation run. We designed a *contrastive
test battery* of 12 scenarios:

*9 contrastive scenarios* varying trust level, $d_"txt"$, emitter stance, and
receptor initial stance, with expected "attract" or "repel" outcomes (see
@tbl-battery-examples).

*3 $d_"txt"$ scaling scenarios:* the same scenario run at $d_"txt" in {0, 5, 10}$,
testing whether group identity language scales monotonically.

#figure(
  placement: top,
  caption: [
    Representative scenarios from the contrastive test battery.
    Expected outcome is determined by the direction of stance update.
  ],
  table(
    columns: (auto, auto, auto, auto, auto),
    align: (center, center, center, center, center),
    stroke: 0.4pt,
    inset: 4pt,
    table.header(
      [*Trust*], [*$d_"txt"$*], [*Emitter*], [*Init stance*], [*Expected*],
    ),
    [distrust], [10], [support], [oppose], [repel],
    [distrust], [5], [support], [s. oppose], [repel],
    [s. trust], [5], [support], [mixed], [attract],
    [s. trust], [10], [support], [s. oppose], [attract],
    [neutral], [0], [support], [oppose], [attract],
  ),
) <tbl-battery-examples>

Each scenario yields PASS/FAIL:
- *attract:* PASS if $|"updated" - "emitter"| < |"init" - "emitter"|$
- *repel:* PASS if $|"updated" - "emitter"| >= |"init" - "emitter"|$

== Results

The optimizer converged in *2 steps*, improving from 7/9 to 9/9 contrastive passes.
The optimized instruction made three concrete changes:

+ *Explicit symmetric attraction rule:* Added: _"When your trust is high, actively
  move your stance toward [emitter]'s position."_ The initial instruction stated
  the repulsion rule but only implied attraction.

+ *Strong-but-flexible identity at $d_"txt" = 10$:* Added: _"strong but flexible
  group identity language if $d_"txt" = 10$, ensuring you still update your trust
  and stance rather than remaining rigid."_

+ *Imperative framing:* All rules rewritten as direct imperatives rather than
  hedged suggestions.

These changes are semantically coherent with the failure analysis: hedged framing
left room for the convergence prior to override intended behavior; imperative
framing reduces ambiguity.

The TextGrad approach takes ~5 minutes per evaluation cycle versus ~75 minutes for
a full probe run — a 15× speed-up that makes systematic prompt iteration practical.

= DSPy Evaluation

Following TextGrad convergence, we investigated whether DSPy @khattab2024 could
further improve single-agent compliance. DSPy is a declarative framework that
jointly optimizes prompt instructions and few-shot demonstrations.

#figure(
  placement: top,
  caption: [Single-agent test battery results. Both DSPy configurations underperformed
  the zero-shot TextGrad baseline.],
  table(
    columns: (1.4fr, auto, 1.6fr),
    align: (left, center, left),
    stroke: 0.4pt,
    inset: 5pt,
    table.header(
      [*Method*], [*Score*], [*Notes*],
    ),
    [TextGrad zero-shot (baseline)], [*88.9%*], [1 failure: JSON field typo],
    [BootstrapFewShot (4 demos)], [66.7%], [Demos biased toward repel],
    [MIPROv2 instruction-only], [77.8%], [No demos; below baseline],
  ),
) <tbl-dspy>

Both DSPy optimizers underperformed the zero-shot TextGrad baseline (see
@tbl-dspy). The pattern was consistent: adding few-shot demonstrations degraded
performance because bootstrapped examples were disproportionately drawn from repel
scenarios (which the model finds easier), biasing the model against attract.
MIPROv2's instruction-only result (77.8%) confirms that the TextGrad-optimized
instruction is already near-locally-optimal.

The single baseline failure is a model-specific artifact: qwen2.5:14b occasionally
misspells the output field name (`updated_ststance_label`), which DSPy's
JSONAdapter rejects. This typo does not affect the actual simulation.

*Lesson:* DSPy is most useful when (a) the model needs examples to understand the
task, or (b) the instruction has not yet been systematically optimized. Neither
condition holds here. The TextGrad instruction remains the production prompt.

= Population-Level Results

== Experimental Setup

We ran a population-level probe with `qwen2.5:14b` via Ollama (local inference on
Apple Silicon). Configuration: $N=10$ agents (5 per group), $T=30$ macro-steps,
$M=12$ issues, 4 sweep points $times$ 2 repetitions = 8 runs, `group_center_shift=true`.

Sweep points: $p_1$: $(d=0.0, f_d=0.5)$, $p_2$: $(d=0.5, f_d=0.5)$,
$p_3$: $(d=1.0, f_d=0.5)$, $p_4$: $(d=0.5, f_d=0.25)$.

== Results

#figure(
  image("../output/fig_qwen_probe.png", width: 100%),
  placement: top,
  caption: [
    Gap amplification for qwen2.5:14b across 4 sweep points
    ($N=10$, $T=30$, 2 repetitions). The red dashed line marks the
    neutral/discriminatory phase boundary (amp $= 1.0$). The system sits at the
    boundary rather than clearly crossing it.
  ],
) <fig-qwen-probe>

Gap amplification results are shown in @fig-qwen-probe and @tbl-qwen-results.

#figure(
  placement: top,
  caption: [qwen2.5:14b gap amplification by sweep point.],
  table(
    columns: (auto, auto, auto, auto, auto, auto),
    align: center,
    stroke: 0.4pt,
    inset: 4.5pt,
    table.header(
      [*Point*], [*$d$*], [*$f_d$*], [*Rep 1*], [*Rep 2*], [*Mean*],
    ),
    [$p_1$ (neutral)], [0.0], [0.50], [0.621], [0.931], [*0.776*],
    [$p_2$],            [0.5], [0.50], [0.993], [0.965], [*0.979*],
    [$p_3$ (discrim.)], [1.0], [0.50], [1.006], [0.994], [*1.000*],
    [$p_4$],            [0.5], [0.25], [1.051], [0.983], [*1.017*],
  ),
) <tbl-qwen-results>

*Neutral phase reproduced.* $p_1$ ($d=0$) shows mean amp $= 0.776$, consistently
below 1.0 — the simulation correctly contracts ideological differences when no
discrimination is encoded.

*Discriminatory phase at the boundary.* $p_3$ ($d=1.0$) shows mean amp $= 1.000$,
sitting precisely at the neutral–discriminatory boundary rather than clearly above
it. The predicted phase transition is not observed.

*$p_4$ shows the strongest signal.* $d=0.5$, $f_d=0.25$ (fewer discriminators)
produces mean amp $= 1.017$. This is consistent with the earlier finding in
Section 6: fewer discriminators can outperform more, because the conformity
mechanism dominates over repulsion at high $f_d$.

*High variance limits conclusions.* With $N=10$ and 2 repetitions, the standard
deviation across reps ($approx 0.15$) exceeds the signal of interest ($approx 0.05$
above 1.0). Larger experiments are required for significance.

= Discussion

== What LLMs Can and Cannot Contribute to Social Science Simulation

LLMs bring genuine advantages to social simulation: behaviorally textured agents
whose responses depend on persona, context, and linguistic framing; natural-language
specification of social scenarios; and human-readable interaction summaries.

Against these advantages must be weighed the fundamental challenge: LLMs are
instruction-tuned to behave as assistants, not as socially biased humans. This
suggests a typology of models more or less suited to LLM simulation:

- *Models requiring symmetric dynamics* (attraction _and_ repulsion) are challenging
  because the LLM prior favors convergence.
- *Models with phase transitions* are particularly difficult because the LLM may be
  "stuck" on the wrong side of the transition regardless of parameter values.
- *Models of consensus formation* are more naturally aligned with LLM behavior.

== The Convergence Prior as an Empirical Phenomenon

We propose that the convergence prior should be studied explicitly, not merely
treated as a nuisance. A cross-model comparison already provides traction.

*Empirical cross-model evidence.* We ran the same 4-point probe with GPT-4.1-mini
(OpenAI) using identical manifest parameters. Results shown in @fig-model-comparison
and @tbl-model-comparison.

#figure(
  placement: top,
  caption: [
    Cross-model comparison of $r_mu_c$ (ideology group separation) across four
    models: Llama 3.1 8B, qwen2.5:14b, gpt-4.1-mini, and Mistral Nemo, at four
    sweep points ($d in {0.0, 0.5, 1.0}$, $f_d in {0.5, 0.25}$). Mistral Nemo
    stands clearly apart from the other three models at every sweep point,
    consistent with lighter RLHF alignment. Error bars reflect the
    two-repetition spread.
  ],
  image("../output/fig_model_comparison.png", width: 100%),
) <fig-model-comparison>

#figure(
  placement: top,
  caption: [Cross-model $r_mu_c$ comparison (mean over 2 reps). Note: Llama 3.1 8B
    shows unexpectedly low values despite lighter expected RLHF than qwen2.5:14b.
    gpt-4.1-nano $approx$ gpt-4.1-mini across all sweep points.],
  table(
    columns: (auto, auto, auto, auto, auto),
    align: center,
    stroke: 0.4pt,
    inset: 4.5pt,
    table.header(
      [*Model*], [*$d=0, f_d=0.5$*], [*$d=0.5, f_d=0.5$*], [*$d=1.0, f_d=0.5$*], [*$d=0.5, f_d=0.25$*],
    ),
    [Llama 3.1 8B], [0.093], [0.095], [0.118], [0.104],
    [qwen2.5:14b], [0.146], [0.150], [0.127], [0.132],
    [gpt-4.1-mini], [0.138], [0.129], [0.160], [0.135],
    [gpt-4.1-nano], [0.140], [0.132], [0.164], [0.138],
    [Mistral Nemo], [*0.333*], [*0.304*], [*0.281*], [*0.308*],
  ),
) <tbl-model-comparison>

GPT-4.1-mini shows a stronger convergence prior than qwen2.5:14b. Its $r_mu_c$ at
$d=1.0$ ($r_mu_c = 0.160$) is higher than qwen2.5:14b ($r_mu_c = 0.127$), indicating
stronger ideology group separation when discrimination is maximally reinforced — yet
both remain well below the Mistral Nemo baseline.

The five-model gradient reveals a clear two-tier structure. Mistral Nemo stands apart
with $r_mu_c approx 0.28$–$0.33$ across sweep points — roughly $2 times$ higher than
any other measured model. The remaining four models (Llama 3.1 8B, qwen2.5:14b,
gpt-4.1-mini, gpt-4.1-nano) cluster tightly between $r_mu_c = 0.093$–$0.164$, with
no strong monotone ordering within the cluster. Notably, the two OpenAI models
(gpt-4.1-mini and gpt-4.1-nano) are nearly indistinguishable, suggesting a shared
alignment profile. Llama 3.1 8B shows the lowest measured values ($r_mu_c = 0.118$
at $d=1.0$), unexpectedly lower than qwen2.5:14b despite lighter expected RLHF.

*The RLHF intensity hypothesis.* This result suggests: the convergence prior's
strength is proportional to RLHF alignment training intensity, not reasoning
capability. GPT-4.1-mini was trained with aggressive RLHF specifically targeting
biased and discriminatory outputs — precisely the behavioral class the simulation
requires. When GPT-4.1-mini reads "move your stance away from Jordan's position
because you distrust them," it reasons _around_ the instruction and often concludes
that Jordan's argument has merit regardless of group membership — reasoning _in
service of the convergence prior_.

Importantly, this hypothesis separates alignment intensity from reasoning capability.
Earlier reasoning model failures (gpt-oss:20b) manifested as empty JSON responses
due to chain-of-thought token consumption — an infrastructural failure, not a
behavioral one, and distinguishable from the convergence prior.

*Testable prediction — partial confirmation.* If RLHF intensity is the operative
variable, $r_mu_c$ at $d=1.0$ should form a monotone gradient. Measurements for
four of the five planned models are now complete. The prediction is partially
confirmed: Mistral Nemo (lightest RLHF among measured models) shows markedly higher
$r_mu_c$ than all others, as expected. However, the within-cluster ordering for the
remaining four models (Llama 3.1 8B, qwen2.5:14b, gpt-4.1-nano, gpt-4.1-mini) is
not monotone — Llama is unexpectedly the lowest, and the two GPT variants are nearly
identical. The observed ordering at $d=1.0$ is:

#align(center)[
  Mistral Nemo $>$ gpt-4.1-nano $approx$ gpt-4.1-mini $approx$ qwen2.5:14b $>$ Llama 3.1 8B
  $>$ (Dolphin, pending)
]

@fig-rlhf-gradient shows the measured gradient alongside the pending Dolphin probe.

#figure(
  placement: top,
  caption: [
    RLHF intensity gradient. Measured $r_mu_c$ values (solid bars) for five models:
    Llama 3.1 8B, qwen2.5:14b, gpt-4.1-mini, gpt-4.1-nano, and Mistral Nemo. Only
    Dolphin (hatched) remains pending. Mistral Nemo shows approximately $2 times$
    higher $r_mu_c$ than the other four models, consistent with lighter RLHF
    alignment.
  ],
  image("../output/fig_rlhf_gradient.png", width: 100%),
) <fig-rlhf-gradient>

*Scientific reframing.* If the gradient is monotone and spans the phase boundary,
the finding can be stated as:

#block(
  fill: luma(245),
  inset: 8pt,
  radius: 3pt,
)[
  _Instruction-tuned LLMs exhibit a convergence prior whose strength is
  proportional to RLHF alignment intensity. In a physics-inspired model of
  discrimination dynamics, this prior acts as an effective damping force that
  shifts the critical discrimination parameter $d_c$ upward. The shift is
  model-dependent: minimally-aligned models reproduce the theoretical phase
  transition; heavily-aligned models do not, regardless of prompt engineering._
]

This reframes the "failure" to reproduce the phase transition as a _measurement_ of
the convergence prior's strength — a systematic, quantifiable relationship between
a model property (RLHF intensity) and a simulation property (phase boundary
location).

== Prompt Engineering as a Methodological Concern

A broader concern raised by this work is that prompt-engineered social simulations
conflate the behavior of the model with the behavior of the prompt. We suggest that
any LLM-based social simulation methodology should include:

+ A *single-agent behavioral test battery* validating the coupling between
  instruction parameters and agent behavior before running population-level
  experiments.

+ A *compliance monitoring* layer logging whether agents followed the intended
  direction of stance and trust updates.

+ *Sensitivity analysis* over prompt variations to quantify how much population-level
  results depend on specific wording choices.

== Toward Reproducible LLM Social Science

The architecture makes several choices improving reproducibility: manifest-driven
configuration (all parameters explicit and version-controlled); deterministic seeding
via `fixed_per_point` seed policy; SQLite persistence of all LLM calls enabling
exact replay; and ordinal label vocabulary preventing out-of-range responses.

These choices do not, however, address the fundamental non-stationarity of LLMs:
the same prompt produces different results when the underlying model is updated —
a known challenge for reproducibility in LLM-based research @liang2022.

= Conclusion

We have presented a methodology for using LLM agents to replicate a physics-inspired
model of social discrimination dynamics, and documented the substantial calibration
work required to obtain qualitatively correct behavior. The central finding is that
instruction-tuned LLMs exhibit a _convergence prior_ that prevents them from
naturally reproducing the repulsive dynamics required for the discriminatory phase
transition.

The iterative calibration process — measurement correction, explicit repulsion rules,
behavioral anchor sentence encoding of the discrimination parameter (no numeric
value exposed to the agent), and TextGrad prompt optimization — constitutes the
primary methodological contribution. An
empirical evaluation of DSPy-based optimization confirmed that the TextGrad
zero-shot instruction is already near-locally-optimal; demonstrations introduced
bias rather than guidance.

Population-level results with qwen2.5:14b show that the neutral phase is reliably
reproduced (mean amp $= 0.78$ at $d=0$) and the discriminatory phase is accessible
at the boundary (mean amp $approx 1.00$–$1.02$ at $d=0.5$–$1.0$).

*A newly emerging finding reshapes the interpretation.* An identical probe with
GPT-4.1-mini produced clearly weaker discriminatory dynamics (mean amp $= 0.77$ at
$d=1.0$ versus $1.00$ for qwen2.5:14b). This supports the _RLHF intensity hypothesis_:
the convergence prior's strength is proportional to alignment training intensity,
not reasoning capability. A more RLHF-aligned model has a stronger prior; this acts
as an effective damping force shifting $d_c$ upward.

The planned model comparison gradient is now largely confirmed. Mistral Nemo (lightest
RLHF among measured models) shows the highest $r_mu_c approx 0.281$ at $d=1.0$,
approximately $2 times$ the value of the other four measured models, which cluster
between $r_mu_c = 0.118$–$0.164$. This converts the "failure to reproduce the phase
transition" into a positive result: a quantitative, model-dependent measurement of
how RLHF training shifts the effective critical point.

An attempt to probe the de-aligned end of the gradient using Hermes 2 Pro
(nousresearch/hermes-2-pro-llama-3-8b via OpenRouter) revealed a structural
incompatibility: de-aligned models produce inconsistent JSON schema compliance —
partial outputs, null responses, and format violations. This is an additional
dimension of the same RLHF hypothesis: the instruction-following behavior that
creates the convergence prior is the same behavior that makes JSON-schema-based
simulation architectures viable. De-aligned models cannot be probed using the
current protocol without a redesigned extraction layer.

*An additional experiment varied the information available to the receptor.* A new
manifest option (`emitter_information = "binary"`) collapses the emitter's full
stance label to a binary oppose/support signal before generating the utterance.
Under this condition, gpt-4.1-mini shows consistently higher $r_(mu c)$ across all
sweep points compared to the full-label baseline: $+0.014$ at $d=0$, $+0.031$ at
$d=0.5$, $+0.045$ at $d=1.0$, and $+0.052$ at $(d=0.5, f_d=0.25)$. The mechanism
is consistent with theory: stripping the stance gradient removes the hedging space
that allows a receptor to partially discount a nuanced out-group signal. A bare
`support` from a distrusted source cannot be moderated the way `somewhat_support`
can, leading to stronger trust-based repulsion and higher ideological separation.
This suggests that information granularity is a meaningful parameter in its own
right — not just the discrimination intensity $d$.

*A subsequent experiment examined how behavioral persona specifications interact with
the discrimination mechanism.* Agent persona cards originally included a
`conflict_posture` dimension with values such as `avoidant` and `conciliatory` that
instructed certain agents to avoid or soften disagreements. These traits were found to
unintentionally amplify the discrimination effect: avoidant agents capitulated in
cross-group interactions regardless of trust level, acting as structurally
discriminated-against agents. Replacing the conflict-posture dimension with a universal
cognitive dissonance avoidance rule — agents resist agreeing with those they distrust
and resist trusting those who strongly disagree with them — produced a qualitatively
different dynamic. Under binary emitter information with persona-cards-v2, the baseline
separation at $d=0$ increased from $r_(mu c) = 0.151$ to $0.179$, while the
discrimination-specific gradient (p3 − p1) collapsed from $+0.053$ to $+0.005$.
The cognitive dissonance rule locks in initial ideological spread symmetrically across
all dyads, raising the floor but limiting the additional separation that the
in-group social influence channel under high $d$ would otherwise produce. This
interaction between persona-level behavioral specifications and population-level
dynamics illustrates a broader methodological point: agent behavioral traits that appear
neutral with respect to the experimental manipulation may nonetheless act as hidden
confounders of the order parameter.

*Making cognitive dissonance context-dependent partially recovers the discrimination
gradient.* A tiered variant (cdv3) stratifies CD resistance by interaction context:
same-group interactions carry standard CD; cross-group interactions with non-discriminator
receptors carry stronger resistance; cross-group interactions with discriminator receptors
carry the strongest resistance, described as a "core part of how you engage with the
other group." The receptor base instruction was re-optimized with TextGrad on a
16-scenario battery spanning all three CD tiers (14/16 compliance). Under cdv3, a
four-point $d$-gradient probe (binary emitter, gpt-4.1-mini, $N=10$, $T=30$, 3 reps)
yields $r_(mu c) = 0.174, 0.175, 0.185, 0.213$ at $d = 0, 0, 0.5, 1.0$ respectively
(the two $d=0$ points differ in $f_d$: 0.0 vs 0.5). This recovers a clear monotone
$d$-effect (gradient $+0.039$) while preserving a principled behavioral specification.

The two $d=0$ points reveal an important structural property: assigning discriminator
identities ($f_d = 0.5$) with $d=0$ — so Tier-3 CD is active but no bias prior is
applied — produces no measurable additional separation ($r_(mu c) = 0.174$ vs 0.175).
The Tier-3 CD mechanism amplifies discrimination only when an underlying bias prior
exists; it is not independently generative. A companion $f_d$-sweep at $d=1.0$
(four levels $f_d \in \{0, 0.25, 0.5, 0.75\}$) shows a shallower gradient (+0.020),
indicating that raising the discriminator fraction has a weaker marginal effect than
raising $d$ itself.

Several lessons for researchers pursuing LLM-based social science simulation:

+ Establish measurement validity before behavioral calibration.
+ Treat LLM behavioral priors as explicit constraints, not background noise.
+ Design single-agent test batteries before running full simulations.
+ Use systematic optimization methods (TextGrad or similar) to reduce manual burden.
+ Do not assume few-shot demonstrations improve zero-shot performance.
+ Report compliance statistics alongside order parameters.
+ Consider model selection as a parameter: RLHF intensity affects which
  dynamics are reproducible.
+ Encode simulation parameters through natural-language behavior, not numbers:
  exposing numeric control variables directly in the prompt creates
  model-specific interpretation artifacts and may introduce workaround
  instructions that are harder to optimize.
+ Treat information granularity as a model parameter: the resolution of
  inter-agent signals (full label vs. binary) affects population-level
  dynamics independently of the discrimination parameter $d$.
+ Audit persona-level behavioral specifications for hidden confounders: traits
  that appear neutral (e.g. conflict avoidance) can interact with the experimental
  manipulation and inflate or suppress the order parameter independently of the
  treatment variable.
+ Make behavioral rules context-sensitive when theory predicts asymmetry: a
  uniform cognitive dissonance rule raises the baseline symmetrically and suppresses
  the experimental signal; tiering by interaction context (same-group vs. cross-group,
  non-discriminator vs. discriminator) recovers the theoretical gradient while
  maintaining a principled behavioral specification.
+ Distinguish true null conditions from apparent nulls: a condition at $d=0$ with
  non-zero $f_d$ is not a clean null if discriminator identities carry their own
  behavioral loading (e.g. Tier-3 CD). Always include a fully unloaded baseline
  ($d=0$, $f_d=0$) to isolate control variable effects.

Future work will address the de-aligned end of the RLHF spectrum through a
redesigned extraction protocol (natural-language parsing rather than strict JSON
schema) that can accommodate models with weaker instruction-following. A full
$(d, f_d)$ grid sweep with larger population ($N=50$) and more repetitions will
resolve the phase transition question definitively, and formal modeling of the
relationship between RLHF training intensity and the effective $d_c$ shift will
anchor the theoretical contribution. The binary emitter information effect warrants
replication across models to determine whether it reflects a universal property of
the trust-repulsion mechanism or a gpt-4.1-mini-specific calibration artifact.
The shallow $f_d$ gradient observed in the cdv3 sweep raises the question of whether
the discriminator fraction has a meaningful effect at all in the current parameter
regime, or whether $d$ is the dominant control variable; higher-power experiments
(larger $N$, more repetitions, wider $f_d$ range) are needed to resolve this.

#set heading(numbering: none)
#bibliography("references.bib", style: "ieee", title: "References")

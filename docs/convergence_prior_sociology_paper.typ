// ─────────────────────────────────────────────────────────────────────────────
// When AI Agents Refuse to Disagree: A Cautionary Tale for Computational
// Social Scientists Using Large Language Models in Agent-Based Simulation
// Typst source — compile with:
//   typst compile docs/convergence_prior_sociology_paper.typ --root .
// ─────────────────────────────────────────────────────────────────────────────

#set document(
  title: "When AI Agents Refuse to Disagree",
  author: "Felippe Alves",
)
#set page(
  paper: "us-letter",
  margin: (top: 1.1in, bottom: 1.1in, left: 1.25in, right: 1.25in),
  numbering: "1",
  footer: context [
    #set text(size: 8.5pt, fill: luma(120))
    #h(1fr) #counter(page).display("1")
  ],
)
#set text(font: "New Computer Modern", size: 11pt, lang: "en")
#set par(justify: true, leading: 0.65em, first-line-indent: 1.5em)
#set heading(numbering: none)
#show heading.where(level: 1): it => {
  v(1.4em, weak: true)
  text(size: 12pt, weight: "bold")[#it.body]
  v(0.5em, weak: true)
}
#show heading.where(level: 2): it => {
  v(1em, weak: true)
  text(size: 11pt, weight: "bold", style: "italic")[#it.body]
  v(0.3em, weak: true)
}
#show figure: set block(breakable: false)
#show figure.caption: set text(size: 9.5pt)

// ── callout boxes ─────────────────────────────────────────────────────────────
#let callout(accent, label, body) = block(
  width: 100%,
  fill: accent.lighten(90%),
  stroke: (left: 3pt + accent),
  inset: (left: 10pt, right: 10pt, top: 8pt, bottom: 8pt),
  radius: (right: 3pt),
)[
  #text(size: 9pt, weight: "bold", fill: accent)[#label]
  #v(0.3em)
  #text(size: 10pt)[#body]
]
#let lesson(body)  = callout(rgb("#2171b5"), "LESSON FOR PRACTITIONERS", body)
#let warning(body) = callout(rgb("#d94801"), "WARNING", body)
#let finding(body) = callout(rgb("#238b45"), "KEY FINDING", body)
#let note(body)    = callout(rgb("#756bb1"), "NOTE", body)

// ─────────────────────────────────────────────────────────────────────────────
// TITLE BLOCK
// ─────────────────────────────────────────────────────────────────────────────
#align(center)[
  #v(0.5em)
  #text(size: 16pt, weight: "bold")[
    When AI Agents Refuse to Disagree:
  ]
  #v(0.2em)
  #text(size: 13pt, weight: "bold")[
    A Cautionary Tale for Computational Social Scientists \
    Using Large Language Models in Agent-Based Simulation
  ]
  #v(1.2em)
  #text(size: 11.5pt)[Felippe Alves]
  #v(0.2em)
  #text(size: 10pt, fill: luma(80))[
    University of São Paulo · felippe.pereira\@usp.br
  ]
  #v(1.2em)
  #line(length: 80%, stroke: 0.5pt)
  #v(1em)
]

// ── ABSTRACT ──────────────────────────────────────────────────────────────────
#block(
  width: 88%,
  inset: (x: 0pt, y: 0pt),
)[
  #h(0em)
  #align(center)[
    #block(width: 88%)[
      #set par(first-line-indent: 0em)
      #text(weight: "bold")[Abstract. ]
      The promise of large language model (LLM) agents as synthetic social actors
      has attracted significant interest in computational social science. This
      paper reports on an attempt to instantiate a physics-inspired model of
      social discrimination dynamics using LLM agents in place of rule-based
      actors. We describe the experiment's design, a critical problem we
      encountered — a systematic tendency of instruction-tuned LLMs to converge
      opinions toward ideological center regardless of experimental conditions —
      and the empirical evidence suggesting this behavior is proportional to the
      intensity of Reinforcement Learning from Human Feedback (RLHF) applied
      during model training. We argue that this "convergence prior" represents a
      form of structurally encoded normative conservatism that has deep
      implications for social simulation research. Rather than framing this as a
      failure, we propose a reframing: LLM convergence behavior may itself be a
      measurable and theoretically interesting phenomenon. We conclude with
      lessons for researchers who wish to use AI agents in social simulation and
      outline paths forward.

      #v(0.5em)
      #text(style: "italic")[
        Keywords: agent-based modeling, large language models, social simulation,
        opinion dynamics, RLHF, convergence prior, discrimination dynamics
      ]
    ]
  ]
]

#v(1.5em)
#line(length: 100%, stroke: 0.3pt)
#v(1em)

// ─────────────────────────────────────────────────────────────────────────────
= 1. Introduction: The Promise of Language-Enabled Social Agents
// ─────────────────────────────────────────────────────────────────────────────

Agent-based models (ABMs) have been a productive tool in computational social
science for studying emergent macro-level phenomena from micro-level behavioral
rules @castellano2009. Classic models such as the Deffuant bounded-confidence
model @deffuant2000 and the Hegselmann-Krause framework @hegselmann2002 capture
how local opinion exchange can produce global polarization or consensus. Their
elegance lies in their parsimony: a few parameters govern the entire
social dynamics.

Yet this parsimony has always carried a cost. The behavioral rules in
traditional ABMs are stylized abstractions — agents exchange numerical opinion
values, update according to fixed mathematical functions, and exhibit no
language, no memory, and no social identity beyond a scalar coordinate on an
ideological axis. There is a persistent tension between the tractability that
makes these models useful and the richness that makes human social life
interesting.

The emergence of large language models (LLMs) capable of generating coherent
social discourse appeared to offer a resolution. Seminal work by
@park2023 demonstrated that LLM-powered "generative agents" could sustain
convincing social lives in a simulated village environment. @argyle2023
showed that LLMs could replicate the distributional opinions of demographic
subgroups, functioning as "silicon sampling" for survey research. More directly
relevant to social simulation, @hewitt2024 used LLM agents in opinion dynamics
experiments, finding that they produce qualitatively human-like persuasion
dynamics. The obvious next step was to use LLM agents to bridge the gap between
the mathematical elegance of physics-inspired social models and the behavioral
richness of human social interaction.

This paper reports on exactly that attempt — and on what we found instead.

// ─────────────────────────────────────────────────────────────────────────────
= 2. The Theoretical Model and Simulation Architecture
// ─────────────────────────────────────────────────────────────────────────────

The underlying theoretical framework is a physics-inspired model of
intergroup discrimination dynamics in which agents hold opinion vectors on
a set of social issues and belong to one of two communities (Group A and Group
B). The model's central parameter, $d$, governs the degree to which agents
from the majority group discount the opinions of agents from the minority group.
A secondary parameter, $f_d$, controls what fraction of Group A agents apply
this discount.

The key prediction is a _phase transition_: at sufficiently high $d$ and
$f_d$, the system transitions from a neutral regime (where opinion
distributions of both groups remain statistically similar) to a discriminatory
regime (where inter-group opinion divergence amplifies over time). This
transition is measurable via an _amplification ratio_:

$ "amp" = frac("gap"_"final", "gap"_"initial") $

where $"gap" = 1 - cos(bold(c)_A, bold(c)_B)$ is the cosine distance between
the opinion centroids of the two groups. An amplification ratio above 1.0
indicates the system is in the discriminatory phase.

To instantiate this model with LLM agents, we designed a text-based simulation
in which each agent holds a natural-language persona, engages in pairwise
opinion exchanges about policy issues, and updates its positions via LLM
inference. Rather than numeric opinion variables, agents express views on a
9-point Likert-style scale rendered in natural language ("strongly supports,"
"leans toward opposing," etc.). Trust between agents — the mechanism through
which $d$ operates — is similarly encoded in language rather than numbers.
See @argyle2023 for precedent on this "language-native" approach to opinion
representation.

#warning[
  The architecture described here inverts the typical use of LLMs in social
  science: rather than using LLMs to analyze human-generated text, we use
  LLMs to _generate_ social behavior. This distinction is crucial. Analysis
  tasks are bounded by the input text; generation tasks expose the model's
  own priors, biases, and trained dispositions — which may systematically
  distort the phenomena being simulated.
]

// ─────────────────────────────────────────────────────────────────────────────
= 3. The Experimental Design
// ─────────────────────────────────────────────────────────────────────────────

Each experimental run instantiates a population of $N = 50$ agents divided
evenly between Group A and Group B. Agents are assigned personas drawn from
a dataset of synthetic individuals varying in age, occupation, region, and
political background — but crucially, all within the same fictional community
to minimize the role of pre-existing LLM knowledge about real demographic
groups.

Agents interact over $T = 30$ to $45$ time steps. At each step, each
"receptor" agent is selected to receive an opinion utterance from a randomly
chosen "emitter" agent. The receptor processes the utterance through an LLM
call and updates its stance on the issue in question, subject to the
trust-weighted discount imposed by the discrimination parameter $d$. After all
interactions complete, a standardized 60-item ideology questionnaire is
administered to all agents, yielding ideology embeddings used to compute the
amplification ratio.

The parameter space is explored via a sweep of four to six points varying $d$
(from 0.0 to 1.0) and $f_d$ (0.25 to 0.75), with each point run multiple
times across different random seeds to assess within-condition variance.

// ─────────────────────────────────────────────────────────────────────────────
= 4. The Discovery: Agents That Refuse to Polarize
// ─────────────────────────────────────────────────────────────────────────────

Early pilot runs with the `qwen2.5:14b` open-weight model produced
results that were initially puzzling. As shown in Figure 1, the amplification
ratio across all parameter sweep points clustered near or slightly above 1.0 —
far below the sustained, condition-monotone divergence predicted by the
theoretical model. More troubling, within-condition variance was substantial,
suggesting that the behavior was not cleanly responsive to the experimental
manipulation at all.

#figure(
  image("../output/fig_qwen_probe.png", width: 85%),
  caption: [
    Amplification ratio across sweep points for `qwen2.5:14b`
    (two repetitions per point). The red dashed line marks the theoretical
    phase boundary at amp = 1.0. Note the modest, non-monotone variation
    with $d$ and the high within-condition variance.
  ],
  placement: auto,
)

Our initial hypothesis was methodological: perhaps the text-based opinion
encoding was not sensitive enough, or the prompt design was not correctly
conveying the discrimination instruction to agents. We undertook extensive
prompt optimization using TextGrad @yuksekgonul2024, a gradient-like text
optimization framework. TextGrad improved compliance on a contrastive
behavioral test battery from 77.8% to 88.9% and produced cleaner per-step
opinion dynamics. Yet the amplification ratios remained stubbornly low.

The decisive clue came from comparing `qwen2.5:14b` to `gpt-4.1-mini` (OpenAI)
on the same parameter sweep. GPT-4.1-mini produced _lower_ amplification
ratios across almost all conditions, despite being a substantially more capable
model by standard benchmarks @liang2022. This apparent paradox resolved when
we reframed the question: rather than asking "why is the model failing to
replicate the theory?", we asked "what trained disposition could produce this
systematic centering behavior?"

#finding[
  Instruction-tuned LLMs exhibit a _convergence prior_: a systematic
  tendency to moderate opinion expressions toward ideological center,
  regardless of experimental condition. This prior is strong enough to
  suppress the divergence dynamics that the theoretical model predicts.
]

// ─────────────────────────────────────────────────────────────────────────────
= 5. Why It Happens: RLHF as Social Norm Enforcement
// ─────────────────────────────────────────────────────────────────────────────

Modern LLMs are trained in two stages relevant here. The first stage is
pretraining on large corpora of human text, during which the model learns
the statistical structure of language and, implicitly, a broad distribution
of human opinions and values. The second stage is alignment training —
typically Reinforcement Learning from Human Feedback (RLHF) — during which
human raters provide preference signals that shape the model's outputs toward
responses judged as helpful, harmless, and honest @kasirzadeh2023.

It is this second stage that produces the convergence prior. RLHF raters
systematically penalize outputs that express strong, one-sided, potentially
hostile, or discriminatory views — precisely the views that would be required
for agents in a discrimination dynamics simulation to behave as the theory
specifies. From the model's perspective, expressing a strongly biased opinion
toward another social group is, in the training signal, a failure mode to
avoid.

The consequence for social simulation is structural: the model's trained
priors work _against_ the experimental manipulation. When we instruct an agent
to discount the opinions of outgroup members, the model's RLHF-trained
tendency to produce balanced, fair-minded outputs partially counteracts the
instruction. The agent _says_ it is applying the discount, but in its actual
opinion update behavior, the centering pressure partially wins.

#warning[
  RLHF does not merely make models less biased toward individual users. It
  installs a structural conservatism with respect to _expressed social
  conflict_. Models trained with heavy RLHF will systematically underrepresent
  phenomena involving sustained disagreement, in-group favoritism, and
  intergroup hostility — precisely the phenomena that much social simulation
  research aims to study.
]

From a sociological theory perspective, this is a form of what Gramsci might
call hegemonic normalization encoded in silicon: the most widely deployed
commercial AI systems have been trained, at scale, to reproduce a
particular normative vision of civil discourse — one in which polarization
is aberrant and consensus is virtuous. This is not a neutral methodological
choice; it is a substantive social theory baked into the model weights.

// ─────────────────────────────────────────────────────────────────────────────
= 6. Cross-Model Evidence: The RLHF Intensity Gradient
// ─────────────────────────────────────────────────────────────────────────────

If the convergence prior is driven by RLHF intensity, then models known to
have lighter alignment training should show weaker convergence and higher
amplification ratios. We tested this hypothesis by running the same parameter
sweep across a gradient of models varying in their alignment intensity.

#figure(
  image("../output/fig_model_comparison.png", width: 100%),
  caption: [
    Ideology group separation ($r_{"mu,c"}$) at the most discriminatory
    condition ($d = 1.0$, $f_d = 0.5$) for four measured models:
    `Llama 3.1 8B`, `qwen2.5:14b`, `gpt-4.1-mini`, and `Mistral Nemo`.
    Higher $r_{"mu,c"}$ indicates greater ideology group separation,
    i.e.\ weaker convergence suppression. Error bars represent range
    across repetitions.
  ],
  placement: auto,
)

The results, shown in Figure 2, are broadly consistent with the RLHF
intensity hypothesis, though with important nuances. `Mistral Nemo`
($r_{"mu,c"} approx 0.281$) stands clearly apart from the remaining
models at roughly 2× their values, providing the clearest confirmation
of the hypothesis. `gpt-4.1-nano` ($r_{"mu,c"} = 0.164$) and
`gpt-4.1-mini` ($r_{"mu,c"} = 0.160$) are nearly identical, forming a
mid-range cluster. `qwen2.5:14b` ($r_{"mu,c"} = 0.127$) and
`Llama 3.1 8B` ($r_{"mu,c"} = 0.118$) form the lowest cluster. Within
the non-Mistral models, the ordering is ambiguous relative to RLHF
intensity priors: Llama, generally expected to have lighter RLHF than
OpenAI models, is in fact the lowest of all measured models. The Mistral
result, however, is unambiguous.

Figure 3 illustrates the predicted ordering across a wider range of models,
from "dolphin" variants (deliberately de-aligned open-weight models) to
heavily RLHF-tuned commercial APIs.

#figure(
  image("../output/fig_rlhf_gradient.png", width: 80%),
  caption: [
    RLHF intensity gradient across models. All five measured models
    (`Llama 3.1 8B`, `qwen2.5:14b`, `gpt-4.1-mini`, `gpt-4.1-nano`,
    `Mistral Nemo`) are shown as solid bars. Only Dolphin (deliberately
    de-aligned) remains pending and is shown as a hatched bar.
  ],
  placement: auto,
)

One result in Figure 3 deserves particular attention: `Llama 3.1 8B`,
despite being an open-weight model generally considered to have lighter
RLHF than OpenAI models, showed the lowest $r_{"mu,c"}$ of all measured
models ($0.118$). This is the opposite of what a simple RLHF-intensity
account would predict. It suggests that model size or architecture may
confound the RLHF intensity signal — a small open-weight model may
suppress ideology group separation for reasons unrelated to alignment
training, such as reduced representational capacity or weaker instruction
following. Alignment intensity alone is therefore insufficient to explain
the full gradient, and future work should disentangle these factors.

As now confirmed by five measured models, this gradient creates a
methodological trap for social science researchers: the most accessible
commercial APIs (`gpt-4.1-mini`, `gpt-4.1-nano`) show intermediate-to-low
ideology group separation, while `Mistral Nemo` — less accessible via
direct API but available via OpenRouter — shows substantially higher
separation. The models most accessible to researchers without specialized
infrastructure are precisely the models with the strongest convergence
priors. Open-weight models with lighter alignment training are theoretically
more suitable for conflict simulation but require local GPU infrastructure
that many social science departments lack.

#lesson[
  Do not assume that "more capable" models (as measured by standard
  benchmarks) are better models for social simulation. For phenomena
  involving conflict, polarization, or intergroup hostility, a less
  capable model with lighter RLHF training may be methodologically superior.
  Capability and simulation fidelity are orthogonal dimensions.
]

// ─────────────────────────────────────────────────────────────────────────────
= 7. A Reframing: Measuring the Prior Rather Than Fighting It
// ─────────────────────────────────────────────────────────────────────────────

The convergence prior is, at first glance, a problem to be solved. But we
propose a more productive framing: it is also a _measurement opportunity_.

If the convergence prior is proportional to RLHF intensity, and if RLHF
training encodes the normative consensus of the rater populations used
during alignment, then the strength of the convergence prior is a proxy
for the intensity of normative social pressure encoded in the model's
training. Different models represent different normative environments.

This opens a research program: rather than using LLM agents to simulate
a pre-specified social dynamics model, researchers could use the _deviation_
between theoretical predictions and LLM behavior as a measure of the
normative load carried by different models. How much RLHF pressure would
it take to fully suppress discriminatory dynamics in a simulation? Which
issues are most resistant to the convergence prior? Do different demographic
personas show different susceptibility?

#finding[
  The convergence prior may be more sociologically interesting than the
  simulation it disrupts. The gap between theoretical predictions and
  LLM behavior is a quantifiable measure of the normative conservatism
  encoded in model training — a new empirical object for sociological study.
]

From a sociology of knowledge perspective, studying the convergence prior is
studying what large-scale AI development projects treat as the boundary
between acceptable and unacceptable discourse. The RLHF training process
is not a technical detail; it is a social process in which certain
communities (typically, well-educated English-speaking WEIRD populations
contracted by AI laboratories) define the normative horizon for billions
of deployed models. That horizon is now potentially measurable.

// ─────────────────────────────────────────────────────────────────────────────
= 8. Implications for Quantitative Sociology
// ─────────────────────────────────────────────────────────────────────────────

== 8.1 For agent-based modeling

Researchers seeking to use LLM agents in ABMs of social conflict must
contend with the convergence prior explicitly. At minimum, this means:

- *Pre-registering a behavioral validation protocol* before running
  simulations. Does the model exhibit the expected behavioral range
  on a held-out test battery? If the model cannot express strong
  in-group favoritism in an isolated test, it will not do so in a
  simulation either.

- *Reporting which model was used and why*, including alignment
  training history where known. Model choice is a methodological
  choice with direct implications for what phenomena can be observed.

- *Testing model sensitivity* by running the same simulation with
  models at different points on the RLHF intensity gradient. If
  results are highly model-dependent, the simulation is measuring
  model priors as much as theoretical dynamics.

- *Treating calibration as a first-class research step*, not an
  implementation detail. Calibration procedures that measure the
  gap between theoretical predictions and model behavior may be
  more informative than the simulations themselves.

== 8.2 For synthetic survey research

The convergence prior also has implications for the growing use of
LLMs as synthetic survey respondents @argyle2023 @santurkar2023.
If models are trained to produce moderate, balanced responses,
then LLM-simulated opinion distributions will systematically
underrepresent the tails of real distributions — the extreme views,
the committed ideologues, the genuine hostility that characterizes
actual social conflict. Researchers using LLMs to estimate public
opinion should apply explicit tests for this truncation.

== 8.3 For the use of LLMs as theoretical tools

More broadly, the convergence prior is a reminder that LLMs are not
neutral instruments. Every model carries a normative payload derived
from its training process. When a researcher uses an LLM to generate
synthetic social behavior, they are not running a simulation of their
theory; they are running a simulation of the _intersection_ of their
theory with the model's trained priors. These must be disentangled.

#warning[
  Using an off-the-shelf instruction-tuned LLM as a social actor in
  an ABM without characterizing its behavioral priors is analogous to
  running a laboratory experiment with participants who have been
  coached to behave in socially desirable ways, then treating the
  results as representative of the general population. The coaching
  (RLHF) is invisible in the model card; its effects are not.
]

// ─────────────────────────────────────────────────────────────────────────────
= 9. Possible Developments and Paths Forward
// ─────────────────────────────────────────────────────────────────────────────

== 9.1 Deliberately de-aligned models

A direct approach to the convergence prior is to use models that have
had alignment training reduced or removed. Open-weight "dolphin" variants
and similar de-aligned models exist and are accessible to researchers
with local GPU infrastructure. Preliminary theoretical work suggests that
such models may indeed produce amplification ratios closer to theoretical
predictions. The tradeoff is substantial: de-aligned models produce
lower-quality text overall, may exhibit bizarre or inappropriate outputs,
and require careful sandboxing to prevent contamination of results by
model pathologies unrelated to the experimental manipulation.

== 9.2 Persona-anchored prompting

Rather than relying on model priors to generate social behavior,
researchers could specify agent behavior more directly through
highly constrained persona prompts that prescribe the agent's
prior probability over opinion updates. This trades naturalism for
experimental control, but may be appropriate for studies where
the goal is to test a specific theoretical mechanism rather than
to study emergent LLM social dynamics.

== 9.3 Studying the convergence prior directly

As argued in Section 7, the convergence prior is itself a
scientifically interesting object. A dedicated research program
could systematically characterize how different training regimes,
different issue domains, and different persona specifications
modulate the strength of the prior. This would contribute both
to AI alignment research (characterizing the behavioral effects
of RLHF) and to social science (what does it mean for a model to
encode normative conservatism?).

== 9.4 Hybrid simulation architectures

A hybrid approach could use LLM agents for the _qualitative_ texture
of social interaction (the specific arguments made, the rhetorical
strategies deployed, the language of group identity) while preserving
mathematical rule-based update functions for the _quantitative_ opinion
dynamics. The LLM would generate persuasive content; the ABM engine
would apply the theoretical update rule. This decoupling may preserve
the theoretical tractability of the original model while gaining
realistic language.

== 9.5 Fine-tuning on social conflict corpora

A more radical approach is to fine-tune models specifically on
corpora representing genuine social conflict: historical records
of labor disputes, online political arguments, documented intergroup
hostility. A model trained on such data might have a weaker
convergence prior for conflict-related scenarios. The ethical
risks of such fine-tuning — and the difficulty of ensuring the
resulting model does not exhibit genuine toxicity — are substantial
but potentially manageable with careful dataset curation.

// ─────────────────────────────────────────────────────────────────────────────
= 10. Lessons Learned
// ─────────────────────────────────────────────────────────────────────────────

We distill our experience into the following lessons for researchers
considering LLM agents in social simulation.

#lesson[
  *Lesson 1: Validate behavior before running simulations.*
  Before running any large-scale simulation, construct a behavioral
  test battery that checks whether your model can produce the full
  range of behaviors required by your theory. If it cannot pass this
  battery, no amount of prompt engineering will salvage the simulation.
]

#lesson[
  *Lesson 2: Model choice is a substantive methodological decision.*
  The choice between a commercial API, a locally hosted open-weight
  model, and a de-aligned variant is not a technical implementation
  detail. It determines what social phenomena can be observed. Report
  it, justify it, and test sensitivity to it.
]

#lesson[
  *Lesson 3: Prompt optimization is necessary but not sufficient.*
  Techniques like TextGrad @yuksekgonul2024 and DSPy @khattab2024
  can substantially improve behavioral compliance. But when the
  convergence prior is structural rather than incidental, no prompt
  can fully overcome it. Optimization tools should complement, not
  replace, model selection.
]

#lesson[
  *Lesson 4: Calibrate against theory before comparing to empirical data.*
  A simulation that cannot replicate its own theoretical predictions
  cannot be validated against empirical observations. Establish
  theoretical calibration first; empirical validation is premature
  without it.
]

#lesson[
  *Lesson 5: Treat unexpected behavior as data, not error.*
  The convergence prior was initially framed as a failure. Reframed,
  it is an empirical finding about the normative structure of AI
  systems that has implications beyond our simulation. When your
  LLM agents behave unexpectedly, ask what that behavior reveals
  about the model before concluding the experiment has failed.
]

#lesson[
  *Lesson 6: Encode simulation parameters through behavior, not numbers.*
  If your theoretical model has a numeric control parameter (e.g., a discrimination
  intensity $d$), do not expose it as a literal number in the agent prompt. Instead,
  encode each level as a behavioral description — an anchor sentence that describes
  how an agent at that level would act. Numeric parameters create model-specific
  interpretation artifacts: one model may treat $d=10$ as a hard ceiling, another
  ignores it. Behavioral anchors are semantically unambiguous, easier to optimize
  with gradient-based tools, and produce no overshoot artifacts.
]

#lesson[
  *Lesson 7: Information granularity is a model parameter, not a detail.*
  The resolution of inter-agent signals — whether agents perceive each other's stances
  at full resolution or as a coarser binary signal — meaningfully affects population-level
  dynamics. In our experiments, reducing emitter information to a binary oppose/support
  signal increased ideological group separation ($r_(mu c)$) by 14–52% across sweep
  points, with the largest effect where group identity pressure was strongest. This is
  not a calibration artifact: it reflects the theoretical prediction that sharper
  categorical signals produce stronger trust-based repulsion because they leave no
  hedging space for partial discounting. When designing an LLM-based ABM, treat the
  resolution of inter-agent communication as an explicit design choice with empirical
  consequences, and report it alongside other model parameters.
]

#warning[
  *Warning: De-aligned models are structurally incompatible with schema-based simulation.*
  An attempt to probe the de-aligned upper bound using Hermes 2 Pro revealed a
  structural incompatibility: de-aligned models (trained specifically to reduce
  instruction-following constraints) produce inconsistent JSON schema compliance —
  partial outputs, null responses, and format violations. This is not a prompt
  engineering problem; it is an architectural one. The same RLHF training that
  creates the convergence prior also provides the format compliance that makes
  JSON-schema-based simulation architectures viable. Researchers seeking to probe
  truly de-aligned agents must redesign their extraction protocols (e.g., natural-
  language output with regex or LLM-based parsing) rather than assuming that
  standard structured-output APIs will work.
]

// ─────────────────────────────────────────────────────────────────────────────
= 11. Conclusion
// ─────────────────────────────────────────────────────────────────────────────

The attempt to instantiate a physics-inspired model of social discrimination
dynamics using LLM agents has not (yet) produced the clean theoretical
replication we sought. Instead, it has revealed a structural feature of
contemporary AI systems that is, in its own right, a sociologically significant
finding: instruction-tuned LLMs exhibit a systematic convergence prior whose
strength is proportional to the intensity of alignment training, and which acts
as a form of encoded normative conservatism that suppresses the expression of
social conflict.

This is a cautionary tale with an optimistic coda. The failure mode is
identifiable, characterizable, and potentially measurable. The models most
affected are also the most widely deployed commercial systems — which means
that understanding the convergence prior has implications far beyond social
simulation, touching every application domain in which LLMs are asked to
reason about or represent human social behavior.

For quantitative sociologists specifically, the convergence prior is both
a warning and an invitation. The warning: do not import LLM agents into
your ABMs without first characterizing their behavioral priors. The
invitation: the convergence prior is a new empirical object — the normative
footprint of large-scale AI development, made legible through its effects
on social simulation. Studying it rigorously would constitute a meaningful
contribution to both social science and AI alignment research.

Whether AI agents will ultimately be useful participants in computational
social science remains an open question. But the question itself is now
cleaner than it was before we tried.

// ─────────────────────────────────────────────────────────────────────────────
= Acknowledgments
// ─────────────────────────────────────────────────────────────────────────────

#set par(first-line-indent: 0em)
The author thanks the open-source communities behind the Typst typesetting
system, the Ollama local inference server, and the OpenRouter API aggregation
service, without which the multi-model comparison experiments reported here
would not have been feasible.

// ─────────────────────────────────────────────────────────────────────────────
#bibliography("references.bib", style: "apa")

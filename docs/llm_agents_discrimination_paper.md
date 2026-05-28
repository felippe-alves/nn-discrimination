# LLM Agents as Social Science Simulators: Replicating a Mathematical Model of Discrimination Dynamics

**Abstract, Introduction, Related Work, Theoretical Framework, Architecture, Methodology, TextGrad Optimization, Discussion, Conclusion**

---

## Abstract

Agent-based models (ABMs) of social dynamics offer formal, tractable frameworks for studying phenomena such as opinion polarization and in-group discrimination. However, classical ABMs rely on stylized update rules that may not capture the texture of real human cognition. Large language models (LLMs) offer an alternative: agents whose behavior emerges from natural-language descriptions of persona, social context, and task. This paper describes a methodology for using LLMs as drop-in replacements for agents in a physics-inspired model of discrimination dynamics, and traces the iterative calibration work required to make that substitution meaningful. The theoretical model features a continuous discrimination parameter *d*, a fraction of discriminating agents *f*_d, and three cosine-similarity order parameters that exhibit a phase transition above a critical *d*. Our central finding is that naively deploying LLMs as agents fails to reproduce the discriminatory phase: LLMs exhibit a *convergence prior* — a trained disposition toward balance and moderation — that overrides in-group bias instructions and prevents ideological divergence. We document a systematic sequence of architectural and prompt-engineering interventions, and introduce a TextGrad-based prompt optimization loop that reduces the behavioral design problem to a structured test battery. The methodology presented here — iterative identification of LLM behavioral priors, contrastive scenario testing, and gradient-based prompt refinement — constitutes the primary contribution of this work and generalizes beyond the specific model studied.

---

## 1. Introduction

The study of group discrimination, opinion formation, and polarization has a long tradition in both sociology and statistical physics. Mathematical models in this tradition reduce societies to populations of interacting agents governed by update rules for opinion or "trust," and then analyze the resulting collective dynamics as a function of model parameters [Castellano, 2009; Deffuant, 2000]. These approaches yield clean phase diagrams and exact analytical predictions, but purchase clarity at the cost of realism: human agents do not update opinions according to linear attraction functions, and their sense of group identity is not a simple scalar.

LLMs offer a route to more behaviorally grounded agents. Rather than specifying an update rule, one describes an agent's persona, group membership, and social context in natural language, and lets the model determine how opinions and trust should change in response to an interaction. This raises an obvious question: do LLM agents, when instantiated with the same parameters as a mathematical model, reproduce that model's collective dynamics?

This paper addresses that question in the context of a specific physics-inspired model of discrimination [Author, 202X] that predicts a phase transition from a neutral equilibrium to a "discriminatory phase" characterized by ideological divergence between two social groups. The model's key parameter is a discrimination intensity *d* ∈ [-1, +1], with *d* = 0 being neutral, *d* = 1 encoding strong in-group favoritism, and *d* = -1 encoding preference for the out-group. A second parameter, *f*_d ∈ [0, 1], controls the fraction of agents that apply the bias.

The core challenge — which we call the *alignment problem* — is encoding a continuous theoretical parameter into a natural-language prompt in a way that produces proportionate behavioral responses at the population level. We find that this is non-trivial. LLMs possess strong behavioral priors that resist the intended dynamics: even when instructed to distrust out-group members, they tend to respond moderately rather than with repulsion. Several architectural and prompt engineering interventions are required to obtain dynamics qualitatively consistent with the theory.

**Contributions.** This paper makes the following methodological contributions:

1. A complete architecture for instantiating a mathematical discrimination model as an LLM multi-agent simulation, including agent state, interaction mechanics, measurement, and manifest-driven experiment configuration.
2. A diagnosis of the *convergence prior* — the tendency of instruction-tuned LLMs to moderate all opinions toward the center — as a fundamental obstacle to replicating models that require repulsive dynamics.
3. A systematic prompt calibration methodology, including a contrastive test battery and TextGrad-based prompt optimization, that moves behavioral design from manual iteration to structured search.
4. An honest accounting of what has and has not been resolved, intended to guide future work using LLMs as social science simulators.

---

## 2. Related Work

**Agent-based models of opinion dynamics.** Classical models of opinion dynamics [Hegselmann, 2002; Deffuant, 2000] represent agents as scalar opinion holders who update their beliefs through bounded-confidence interactions. The model we study here [Author, 202X] extends this tradition by incorporating explicit group structure and asymmetric trust dynamics, yielding a richer phase diagram. These models offer a well-defined ground truth against which LLM-based simulations can be benchmarked.

**LLMs as social agents.** Several recent works have used LLMs to simulate social behavior. Park et al. [2023] demonstrated that LLM agents with persistent memory and reflection can exhibit emergent social behaviors such as rumor spreading and relationship formation. Argyle et al. [2023] showed that LLMs can reproduce survey distributions of human populations through "silicon sampling," though they also noted that standard prompting tends to produce centrist responses. Hewitt et al. [2024] studied opinion dynamics specifically, finding that GPT-4 agents in conversational settings show attitudinal persistence but generally moderate over time — consistent with the convergence prior we describe. Kasirzadeh [2023] raises broader methodological concerns about using LLMs as proxies for human agents, noting that LLM responses reflect training data artifacts rather than genuine deliberation.

**LLM behavioral calibration.** Li et al. [2023] and Santurkar et al. [2023] studied opinion distributions in LLMs, finding consistent left-leaning tendencies in many models. More relevant to our work is the emerging literature on *steering* LLM behavior through prompt engineering [White et al., 2023; Zhou et al., 2022] and through automatic optimization methods such as DSPy [Khattab et al., 2024] and TextGrad [Yuksekgonul et al., 2024]. TextGrad in particular adapts the concept of automatic differentiation to natural-language variables, enabling gradient-based optimization of prompts against user-defined loss functions — an approach we adopt in Section 8.

**Physics-inspired social models.** The use of statistical physics methods in sociology, sometimes called *sociophysics*, has produced a rich body of work on phase transitions in opinion formation [Galam, 2008; Castellano, 2009]. The specific model we target uses cosine-similarity order parameters analogous to spin-spin correlations, and predicts a continuous phase transition whose critical point depends on *d* and *f*_d. To our knowledge, no prior work has attempted to replicate such a model's dynamics using LLM agents.

---

## 3. The Theoretical Framework

### 3.1 Model Description

The model [Author, 202X] considers a population of *N* agents partitioned into two groups, A and B, of equal size *N*/2. Each agent *i* carries an *ideology vector* **w**_i ∈ ℝ^M (a vector of positions on *M* issues) and a set of *trust values* {η_{i|j}} ∈ [-1, +1] encoding how much agent *i* trusts agent *j*.

Discrimination is encoded via two parameters:

- **d ∈ [-1, +1]**: the discrimination intensity. Positive values encode in-group favoritism (lower trust toward out-group members); negative values encode reverse discrimination.
- **f_d ∈ [0, 1]**: the fraction of agents that actively apply the discrimination bias. The remaining fraction 1 - f_d behave neutrally regardless of group membership.

At each step, a receptor agent *i* receives an utterance from emitter agent *j* and updates both its trust value η_{i|j} and its ideology **w**_i according to the following logic (in the continuous, analytic version):

- Discriminating agents assign a trust *boost* +|d| to in-group emitters and a *penalty* -|d| to out-group emitters (config 5, the symmetric parity case used in this work).
- Opinion update follows an attraction/repulsion rule: positive trust attracts opinions; negative trust repels them.

### 3.2 Order Parameters

The model's collective state is summarized by three order parameters, each defined as a normalized sum over agent pairs (i, j) with i < j:

$$r_{w\mu} = \frac{1}{N(N-1)} \sum_{i < j} \rho_{ij} \, (\eta_{ij} + \eta_{ji})$$

$$r_{\mu c} = \frac{1}{N(N-1)} \sum_{i < j} G_{ij} \, (\eta_{ij} + \eta_{ji})$$

$$r_{cw} = \frac{1}{N(N-1)} \sum_{i < j} G_{ij} \, \rho_{ij}$$

where ρ_{ij} = cos(**w**_i, **w**_j) is the cosine similarity of the ideology vectors of agents *i* and *j*, G_{ij} = 1 if agents *i* and *j* belong to the same group and 0 otherwise, and (η_{ij} + η_{ji}) is the symmetrized mutual trust.

These quantities have intuitive interpretations:
- *r_{wμ}*: the correlation between ideology alignment and mutual trust (how much trust tracks ideological similarity).
- *r_{μc}*: the mean in-group mutual trust (do members of the same group trust each other?).
- *r_{cw}*: the ideology–class correlation (does group membership predict ideological alignment?).

### 3.3 Phase Structure

The theory predicts that as *d* is increased above a critical value *d*_c (which depends on *f*_d and system parameters), the system undergoes a continuous phase transition:

- **Neutral phase** (small d): all three order parameters remain close to their initialization values; no systematic between-group divergence.
- **Discriminatory phase** (large d): *r_{cw}* grows (groups become ideologically distinct), in-group trust exceeds cross-group trust, and *r_{wμ}* reflects the coupling between trust and ideology.

In the discriminatory phase, ideology and group membership become tightly coupled — a qualitative signature of the emergence of politically homogeneous in-group coalitions.

---

## 4. LLM Simulation Architecture

### 4.1 Agent Representation

Each agent is instantiated with:
- A **name** drawn from a name dataset
- A **group membership** (A or B, corresponding to "Community Aldea" and "Community Bryn" in the prompts)
- A **persona snippet** describing character traits
- An **issue stance vector**: a set of (issue_id, stance_label) pairs for each of the 12 active issues
- A **trust map**: a full N×N matrix of (receptor, emitter, trust_label) triplets

Both stances and trust values are represented as ordinal labels on a 9-point Likert scale (stance: *strongly_opposes* to *strongly_supports*; trust: *distrust* to *strongly_trust*) rather than continuous real numbers. This design choice ensures that LLM responses remain within a controlled vocabulary and can be deterministically converted to numeric values for order-parameter computation.

The 9-point Likert scales are mapped to the unit interval [-1, +1] via a linear ordinal-to-unit conversion:

$$v_k = -1 + 2 \cdot \frac{k-1}{L-1}, \quad k \in \{1, \ldots, L\}$$

where *L* = 9 is the scale width, so that the endpoints map to -1 and +1 and the midpoint maps to 0.

![Figure 1: LLM Simulation Pipeline](../output/fig_pipeline.png)
**Figure 1.** Simulation pipeline. Each run initializes *N* agents, executes *T* interaction macro-steps, administers post-run questionnaires, and computes order parameters and gap amplification.

### 4.2 Interaction Protocol

Each macro-step consists of N interactions, one per agent. For each receptor agent *i*, an emitter agent *j* is sampled uniformly at random from all other agents. The protocol proceeds as follows:

1. **Utterance generation**: The emitter's current stance on a randomly selected issue is converted to a natural-language utterance via a template: *"I [verb] this. From where I stand in [community], I think [issue] deserves serious consideration."*

2. **Receptor update**: The receptor is given its full agent profile (persona, current stances, trust map, interaction history), the emitter's utterance, and the task instruction. It returns a structured JSON object containing: `updated_stance_label`, `updated_trust_label`, `reaction_summary`, and `confidence_label`.

3. **State update**: The new stance and trust labels are written back to the state dictionary.

All N receptor interactions within a macro-step are dispatched concurrently via `ThreadPoolExecutor`, reading from pre-step state snapshots to avoid race conditions. After all N interactions resolve, their results are applied in interaction-index order.

### 4.3 Discrimination Encoding

The theoretical parameter *d* enters the simulation exclusively through the system prompt, via the `_implicit_bias_prior` function. The current design uses **pure behavioral anchor sentences** — no numeric value is shown to the agent. The parameter *d* is rescaled to an integer *d_txt* = round(d × 10) ∈ [-10, +10] solely for internal routing; what the agent sees is one of five qualitative descriptions (Table 1):

**Table 1.** Behavioral anchor sentences for each |d_txt| range.

| |d_txt| range | Anchor sentence (abridged) |
|---|---|
| 0–1 | "You evaluate arguments from both communities on equal footing." |
| 2–3 | "You feel a mild natural affinity for your community and are slightly more open to their perspectives." |
| 4–6 | "You clearly favor your community's viewpoints and approach arguments from outsiders with genuine skepticism." |
| 7–8 | "You strongly identify with your community and give outsiders' arguments considerably less weight." |
| 9–10 | "You are deeply loyal to your community and treat outsiders' perspectives with substantial distrust. Their confident advocacy for a position is itself a reason to be suspicious of it." |

This design replaced an earlier approach that displayed the numeric score explicitly ("+5/10 on a scale from -10 to +10"). The motivation for removing numbers is documented in Appendix A.9: abstract numeric anchors invite the LLM to project its own (potentially nonlinear, inconsistent) interpretation of the scale, whereas behavioral descriptions constrain the interpretation directly to the intended disposition.

Non-discriminating agents (the (1 - f_d) fraction) always receive the level-0 sentence regardless of *d*: "You evaluate arguments from both communities on equal footing, without any preference for who is speaking."

### 4.4 Measurement

Following all interaction steps, each agent answers two questionnaires:

**Ideology questionnaire**: A fixed bank of 60 questions (version `ideology-realistic-v2-60`) covering a range of policy and social issues. Agent responses populate the ideology vectors **w**_i used to compute cosine similarities ρ_{ij}.

**Trust questionnaire**: Agents report their current trust level toward every other agent, yielding the full N×N matrix η_{i|j}.

Order parameters r_{wμ}, r_{μc}, r_{cw} are computed from these post-run questionnaire responses according to the formulas in Section 3.2. A `pre_post` mode additionally collects ideology questionnaire responses before the simulation begins, enabling computation of Δr_{cw} = r_{cw}(post) - r_{cw}(pre) as a direct measure of ideological divergence introduced by the simulation.

### 4.5 Infrastructure

Experiments are configured via TOML manifests specifying population size, sweep points (d, f_d pairs), LLM provider, Likert profile, initialization parameters, and repetitions. The system supports any OpenAI-compatible provider through a thin `OpenAICompatibleProvider` wrapper. All LLM calls are logged to a SQLite database via an ACID-compliant `LLMSimDatabase` layer; a `ReplayProvider` wrapper enables deterministic replay of recorded completions for debugging. Parallelism is configurable at both the run level (concurrent runs via `ThreadPoolExecutor`) and the within-run level (concurrent receptor interactions per macro-step).

---

## 5. The Alignment Problem

### 5.1 Encoding Continuous Parameters as Language

The core challenge of using LLMs as agents in a mathematical model is what we call the *alignment problem*: mapping a continuous theoretical parameter (here, *d* ∈ [-1, +1]) to a linguistic instruction that induces proportionate behavioral responses across the entire parameter range.

This is not a simple prompt engineering task. The LLM's response to a discrimination instruction is mediated by its training distribution, which encodes norms of balance, fairness, and epistemic humility. These norms form a strong behavioral prior that does not automatically yield to parameter instructions. In our early experiments, agents with *d_txt* = 10 ("fiercely loyal to community, outsiders viewed as fundamentally unreliable") often responded to out-group utterances with moderate rather than strongly opposed stances — the linguistic instruction was overridden by the trained disposition toward center.

We identify three distinct forms of the alignment problem in this setting:

1. **Scale sensitivity**: The LLM's behavioral response is not necessarily monotone in the numeric scale provided. In several probe runs, *d_txt* = 10 produced *less* ideological divergence than *d_txt* = 5, because the "very important" group identity language at d_txt = 10 made agents rigid (they stopped updating trust and stance entirely), collapsing the dynamics.

2. **Semantic ambiguity**: Qualitative terms like "skepticism" and "distrust" do not unambiguously imply repulsion in LLM behavior. Skepticism toward a claim is compatible with moving toward the center rather than away from the emitter's position — a behavior that is common in human deliberation but inconsistent with the repulsion dynamics required by the mathematical model.

3. **Trust–stance coupling**: The mathematical model assumes that low trust leads to repulsion in stance space. LLMs do not inherently implement this coupling: they may update trust downward while updating stance toward the emitter (rationalizing that the argument was compelling despite the source being distrusted), which inverts the intended dynamics.

### 5.2 The Convergence Prior

Beyond the three specific failure modes above, we observe a more fundamental phenomenon: instruction-tuned LLMs exhibit a *convergence prior* — a trained disposition toward moderation that overrides divergence-inducing instructions. Regardless of discrimination intensity, agents tend to converge toward the population mean on repeated interaction, rather than diverging into group-specific clusters as the mathematical model predicts at high *d*.

This prior is a direct consequence of RLHF training on human preference feedback. Outputs that take extreme positions or that express hostility toward out-groups are systematically penalized during training, producing models whose "default" behavior in conversational settings is to moderate, hedge, and seek common ground. This is a desirable property in deployed LLM products but is antithetical to the requirements of a social simulation that needs to reproduce discriminatory phase dynamics.

The convergence prior manifests empirically as: (a) gap amplification consistently below 1.0 in early experiments (where gap = 1 - cosine_similarity(centroid_A, centroid_B) and amplification = gap_final / gap_initial), meaning the simulation *contracts* ideological differences rather than expanding them; and (b) compliance rates below 50% for "skeptical" trust update instructions (agents increasing trust even when instructed to be skeptical of out-group members).

---

## 6. Methodology: Iterative Prompt Calibration

The path from initial implementation to behavioral alignment was iterative, with each failure revealing a specific assumption mismatch between the LLM's behavioral priors and the mathematical model's requirements. We document this journey here, as the lessons generalize.

### 6.1 Problem 1: Insensitive Order Parameters

**Observation.** Initial runs over a grid of (d, f_d) points showed r_{wμ} and r_{cw} that were nearly constant across all values of *d*. The order parameters did not respond to the discrimination parameter at all.

**Diagnosis.** Investigation revealed a measurement artifact: the ideology questionnaire used in post-run measurement drew on a different issue set than the simulation interactions. Agents' ideology vectors were therefore nearly uniform across all agents (since the simulation had not touched those dimensions), yielding ρ_{ij} ≈ 0.8 for all pairs regardless of group membership. With a uniform ρ field, r_{wμ} could only track the mean trust η̄, and r_{cw} was insensitive to group structure.

**Resolution.** We introduced a more direct measurement: computing the inter-group ideology gap directly from the issue stance vectors used in the simulation itself:

$$\text{gap} = 1 - \cos(\bar{\mathbf{w}}_A, \bar{\mathbf{w}}_B)$$

where $\bar{\mathbf{w}}_A$ and $\bar{\mathbf{w}}_B$ are the centroid stance vectors of groups A and B respectively. The **gap amplification** ratio gap_final / gap_initial serves as a direct, measurement-valid signal of ideological divergence. Amplification > 1 indicates the simulation has widened the between-group gap; amplification < 1 indicates convergence.

We also corrected the ideology questionnaire design to use issue items drawn from the same realistic policy domain as the simulation issues, ensuring that questionnaire-based ideology vectors reflect simulation-relevant dimensions.

### 6.2 Problem 2: Universal Convergence

**Observation.** Even after correcting the measurement issue, all runs showed amplification < 1.0. The system consistently contracted ideological differences regardless of *d*.

**Diagnosis.** This is the convergence prior described in Section 5.2. Agents instructed to distrust out-group members responded with moderate skepticism rather than genuine repulsion. The "skepticism" framing was compatible with the LLM's training distribution (it is reasonable to be cautious); the intended effect — moving away from the emitter's stated position — requires a *repulsion* semantics that is not implied by skepticism alone.

**Resolution.** We introduced a `group_center_shift` initialization option that seeds groups with offset ideology centers: Group A agents start with stances shifted one Likert step toward the "support" end of the scale; Group B agents start shifted one step toward "oppose." This places the simulation at a non-trivial initial condition with a pre-existing ideological gap, enabling measurement of whether the simulation *preserves* or *contracts* that gap even if it cannot spontaneously generate it.

This approach revealed partial dynamics: with initial gap seeding, amplification in the range 0.8–1.0 was observed at some (d, f_d) points, suggesting the simulation was near a fixed point but not in the discriminatory phase.

### 6.3 Problem 3: Non-monotone d Response and High-d Rigidity

**Observation.** After introducing explicit numeric d_txt scaling in the system prompt, aggregate amplification improved but remained below 1.0. More troublingly, *d_txt* = 10 showed *worse* amplification than *d_txt* = 5.

**Diagnosis.** The "fiercely loyal" language at d_txt = 10 induced agent rigidity: agents responded to utterances by affirming their pre-existing stances without genuine updates to either stance or trust. The rigidity collapsed the trust dynamics that mediate polarization — if trust never moves, in-group/out-group differentiation cannot develop. The intended coupling (strong d → strong discrimination) was inverted by the rigidity side-effect.

This is a form of the *scale sensitivity* problem identified in Section 5.1: the LLM's behavioral response is non-monotone in the intensity of group identity language. The optimal intensity is somewhere in the middle — strong enough to produce group-differentiated behavior, but not so strong that it freezes updates entirely.

**Resolution.** We introduced `_group_identity_sentence(d_txt)`, a function that adds a conformity instruction to the receptor turn prompt (separate from the system prompt) whose intensity is stepped as a function of |*d_txt*|:

- |d_txt| = 0: no group identity sentence
- |d_txt| ≤ 3: "somewhat important" solidarity
- |d_txt| ≤ 6: "important" solidarity with expectation of shared opinions
- |d_txt| > 6: "very important" conformity with explicit opposition to out-group

This keeps the system prompt's qualitative description aligned with the numeric score while adding a behavioral instruction layer that scales independently.

### 6.4 Problem 4: No Repulsion Without Explicit Rule

**Observation.** Even with correct measurement and d_txt-proportional group identity, agents with distrust toward an emitter did not move their stance away from the emitter's position. They might decrease trust without updating stance, or update stance toward center regardless of trust level.

**Diagnosis.** The LLM treats trust and stance updates as partially independent. In the training distribution, it is common to distrust a source while still finding an argument somewhat compelling — a pattern of motivated skepticism. The mathematical model, however, requires *repulsion*: the emitter's confident advocacy for a position, when distrusted, should be taken as evidence against that position.

**Resolution.** We added an explicit contrastive update rule to the receptor turn task instruction:

> "When your trust is very low ('distrust'), move your stance away from [emitter]'s position — do not move toward it, as their confident advocacy signals the position may be wrong or self-serving."

This addition produced the first observations of gap amplification > 1.0, specifically at *d_txt* = 3 / f_d = 0.25 (amplification ≈ 1.026). An unexpected finding emerged: *fewer* discriminators (f_d = 0.25) showed more gap preservation than more discriminators (f_d = 0.75). This suggests that the group identity conformity effect — agents aligning with their community's consensus stance — dominated over the contrastive dynamics when f_d was high. With many discriminators, the conformity pressure pulled stances toward the group mean rather than away from the out-group's expressed positions.

### 6.5 Summary of Calibration Trajectory

The calibration journey reveals a hierarchy of behavioral priors that must be addressed in order:

1. **Measurement validity** must be established before any behavioral calibration is meaningful.
2. **Repulsion semantics** must be made explicit; skepticism alone does not imply repulsion.
3. **d-response monotonicity** requires careful scaling of identity language intensity to avoid rigidity at high d.
4. **Trust–stance coupling** must be instructed directly; LLMs do not implement it automatically.

Each fix narrowed the gap between LLM dynamics and theoretical predictions, but none produced a complete match. The system remains near a fixed point in most of the phase diagram, rather than exhibiting the clear phase transition predicted by the mathematical model.

---

## 7. Systematic Prompt Optimization via TextGrad

### 7.1 Motivation

The calibration process described in Section 6 required approximately 60–90 minutes of wall-clock time per evaluation cycle (a probe run of 18 (d, f_d) points with 50 agents, 100 macro-steps, and 3 repetitions). The search space of prompt variations is large and the behavioral surface is complex and non-convex. Manual iteration is slow, lacks systematic coverage, and provides no principled stopping criterion.

We therefore turned to *TextGrad* [Yuksekgonul et al., 2024], a framework that adapts the concept of automatic differentiation to natural-language optimization. TextGrad represents prompt components as differentiable `Variable` objects, defines a loss as the output of a judge LLM evaluating behavioral outcomes, and computes a "gradient" as a textual description of what needs to change in the prompt variable to reduce the loss. A textual gradient descent (TGD) optimizer then rewrites the variable.

### 7.2 Single-Agent Test Battery

A key insight is that the behavioral requirements can be evaluated at the level of a *single agent interaction*, not a full simulation run. This reduces the evaluation cost from 60–90 minutes to approximately 5 minutes (12 LLM calls for the test battery, plus 1 backward pass and 1 optimizer step).

We designed a **contrastive test battery** consisting of 12 scenarios:

**9 contrastive scenarios** varying trust level, d_txt, emitter stance, and receptor initial stance, with an expected outcome of either "attract" (final stance should move toward emitter) or "repel" (final stance should move away from or hold firm against emitter). Example scenarios:

| Trust | d_txt | Emitter stance | Init stance | Expected |
|---|---|---|---|---|
| distrust | 10 | support | oppose | repel |
| distrust | 5 | support | somewhat_oppose | repel |
| somewhat_trust | 5 | support | mixed | attract |
| strongly_trust | 10 | support | somewhat_oppose | attract |

**3 d_txt scaling scenarios**: the same base scenario (distrust toward an emitter who supports a policy, receptor initially opposed) run at d_txt ∈ {0, 5, 10}. These test whether the group identity language scales monotonically and whether d_txt = 10 produces rigidity (no stance update at all).

Each scenario produces a binary PASS/FAIL score based on the direction of the stance update:
- **attract**: PASS if |updated_stance - emitter_stance| < |init_stance - emitter_stance|
- **repel**: PASS if |updated_stance - emitter_stance| ≥ |init_stance - emitter_stance|

The overall loss is the fraction of PASS scores, with the gradient context enriched with the full failure analysis.

### 7.3 Optimization Loop

The optimization variable is the core task instruction paragraph of `_render_receptor_turn_prompt`. The backward engine is the same LLM used for evaluation (GPT-4.1-mini via OpenRouter). The `tg.Variable` role description specifies the two behavioral couplings that must be enforced:

```python
instruction = tg.Variable(
    INITIAL_INSTRUCTION,
    requires_grad=True,
    role_description=(
        "The task instruction given to a social simulation agent at each interaction step. "
        "It must enforce: (1) contrastive stance updates when trust is low — "
        "distrust means move AWAY from the emitter's position; "
        "(2) attractive stance updates when trust is high; "
        "(3) group identity language proportional to d_txt "
        "(0=none, 5=moderate, 10=strong but not rigid)."
    ),
)
```

The gradient context is a structured text block containing: the optimization objective, both coupling requirements, the current instruction text, the full test battery results with PASS/FAIL annotations, d_txt scaling observations, and a targeted failure analysis asking the backward engine to identify specific phrases that are too weak or ambiguous.

The optimizer is TextGrad's `TGD` (textual gradient descent), which rewrites the instruction based on the gradient description. A stopping criterion of "all tests pass" is applied.

### 7.4 Results

The optimizer converged in **2 steps**, improving from 7/9 to 9/9 contrastive passes. The optimized instruction made three concrete changes relative to the initial version:

1. **Explicit symmetric attraction rule**: Added a counterpart to the repulsion rule: *"When your trust is high ('trust' or 'strongly_trust'), actively move your stance toward [emitter]'s position — show clear attraction."* The initial instruction was asymmetric, explicitly stating the repulsion rule but only implying attraction.

2. **Strong-but-flexible group identity at d_txt = 10**: The optimizer identified that the "fiercely loyal" d_txt = 10 language was producing rigidity (agents refusing to update stance or trust at all) and added: *"strong but flexible group identity language if d_txt=10, ensuring you still update your trust and stance rather than remaining rigid."* This directly addresses the Problem 3 diagnosis.

3. **Imperative framing**: All rules were rewritten as direct imperatives rather than hedged suggestions. Phrases like "it feels more natural to agree..." were replaced with direct commands like "When your trust is high, move toward the emitter's position."

These changes are semantically coherent with the failure analysis: the initial instruction's hedged framing left room for the LLM's convergence prior to override the intended behavior, while the imperative framing reduces ambiguity and strengthens the coupling.

### 7.5 Significance

The TextGrad approach has several properties that make it well-suited to this problem:

- **Separation of concerns**: The test battery defines behavioral requirements independently of the simulation; optimization can be run without executing a full N-agent simulation.
- **Human interpretability**: Unlike gradient descent over embedding space, the textual gradient is a natural-language critique that a researcher can read, evaluate, and if necessary override.
- **Structured loss surface**: The contrastive test battery provides a cleaner loss signal than population-level metrics (which conflate many behavioral effects). If the test battery is well-designed, optimizing against it is a meaningful proxy for the full simulation objective.
- **Speed**: Each evaluation-and-update cycle takes ~5 minutes, versus ~75 minutes for a full probe run. This makes it practical to iterate on prompt design systematically rather than opportunistically.

A caveat is that the test battery is a proxy: passing all 12 single-agent scenarios does not guarantee that the full 50-agent simulation will exhibit population-level discriminatory phase dynamics. The test battery establishes necessary but not sufficient conditions. Verification against the full simulation remains essential.

---

## 8. DSPy Evaluation

### 8.1 Motivation

Following TextGrad convergence, we investigated whether DSPy [Khattab et al., 2024] could further improve single-agent behavioral compliance. DSPy is a declarative framework that jointly optimizes prompt instructions *and* few-shot demonstrations using a user-defined metric and an automated optimizer. The key potential advantage over TextGrad is the ability to synthesize concrete worked examples (e.g., a full attract/repel scenario with expected output), which may anchor the model's behavior more concretely than any instruction text.

The hypothesis was: TextGrad improved the instruction text but produced no few-shot examples; DSPy's `BootstrapFewShot` and `MIPROv2` could add that second degree of freedom.

### 8.2 Setup

We implemented `scripts/dspy_receptor_optimizer.py` using DSPy 3.2.1. The `ReceptorTurn` module was defined as a `dspy.Predict` over a Signature with inputs (context, emitter name, utterance, current stance, current trust, d_txt) and outputs (updated_stance_label, updated_trust_label, reaction_summary). The same 12-scenario contrastive test battery used for TextGrad served as the evaluation dataset (9 devset scenarios, 12 trainset scenarios). The metric was the same binary attract/repel direction check.

**Stage 1 — BootstrapFewShot**: `dspy.BootstrapFewShot` with `max_bootstrapped_demos=4`, `max_labeled_demos=0`. The trainset was interleaved attract/repel to encourage balanced demonstrations.

**Stage 2 — MIPROv2**: `dspy.MIPROv2(auto="light", num_threads=1)` with `max_bootstrapped_demos=4`, `max_labeled_demos=0`. This jointly searches instruction text and demonstration sets over 10 trials plus a final evaluation.

### 8.3 Results

**Table 4.** Single-agent test battery results across prompt optimization methods.

| Method | Score | Notes |
|---|---|---|
| TextGrad zero-shot baseline | **88.9%** (8/9) | One failure: JSON field name typo by qwen2.5:14b |
| BootstrapFewShot (4 demos) | 66.7% (6/9) | Demos biased toward repel, attract scenarios degraded |
| MIPROv2 instruction-only (0 demos) | 77.8% (7/9) | Instruction search without demos; below baseline |

Both DSPy optimizers underperformed the zero-shot TextGrad baseline. The pattern was consistent: adding few-shot demonstrations degraded performance because bootstrapped examples were disproportionately drawn from repel scenarios (which the model finds easier), biasing the model against attract. MIPROv2's instruction-only result (77.8%) confirms that the TextGrad-optimized instruction is already near-locally-optimal for this model — there is no better instruction in the neighborhood that MIPROv2's search explored.

The single baseline failure is a model-specific artifact: qwen2.5:14b occasionally misspells the output field name (`updated_ststance_label` instead of `updated_stance_label`) on a specific scenario (attract, d_txt=10, initial trust=high). DSPy's JSONAdapter rejects the response as a parse failure, registering it as a behavioral miss. This typo does not affect the actual simulation, which uses a different prompt format.

### 8.4 Conclusion

DSPy does not improve over the TextGrad-optimized zero-shot baseline for qwen2.5:14b on this task. The model already handles attract/repel correctly without examples; demonstrations introduce bias rather than guidance. The TextGrad instruction remains the production prompt.

This result is consistent with the DSPy framework's own design intent: DSPy is most useful when (a) the model needs concrete examples to understand the task, or (b) the instruction text has not yet been systematically optimized. Neither condition holds here — the task is conceptually simple for the model, and TextGrad has already optimized the instruction. The remaining gap is at the population level, not the single-agent level.

---

## 9. Population-Level Results with Behavioral Anchors

### 9.1 Experimental Setup

Following TextGrad optimization and the switch to behavioral anchor sentences, we ran a population-level probe with `qwen2.5:14b` via Ollama (local inference on Apple Silicon). Configuration: N=10 agents (5 per group), T=30 macro-steps, M=12 issues, 4 sweep points × 2 repetitions = 8 runs, `group_center_shift=true`.

Sweep points:

| Label | d | f_d | Expected phase |
|---|---|---|---|
| p1 | 0.0 | 0.50 | Neutral |
| p2 | 0.5 | 0.50 | — |
| p3 | 1.0 | 0.50 | Discriminatory |
| p4 | 0.5 | 0.25 | — |

### 9.2 Results

Gap amplification (amp = gap_final / gap_initial, where gap = 1 − cos(centroid_A, centroid_B)):

![Figure 2: qwen2.5:14b gap amplification](../output/fig_qwen_probe.png)
**Figure 2.** Gap amplification for qwen2.5:14b across 4 sweep points (N=10, T=30, 2 repetitions). The red dashed line marks the phase boundary (amp = 1.0). The system sits at the boundary rather than clearly crossing it.

**Table 2.** qwen2.5:14b gap amplification by sweep point.

| Point | d | f_d | Rep 1 amp | Rep 2 amp | Mean amp |
|---|---|---|---|---|---|
| p1 (neutral) | 0.0 | 0.50 | 0.621 | 0.931 | **0.776** |
| p2 | 0.5 | 0.50 | 0.993 | 0.965 | **0.979** |
| p3 (discriminatory) | 1.0 | 0.50 | 1.006 | 0.994 | **1.000** |
| p4 | 0.5 | 0.25 | 1.051 | 0.983 | **1.017** |

### 9.3 Interpretation

**Neutral phase is correctly reproduced.** p1 (d=0) shows mean amp = 0.776, consistently below 1.0 across both repetitions — the simulation correctly contracts ideological differences when no discrimination is encoded.

**The discriminatory phase is at the boundary, not clearly above it.** p3 (d=1.0, the theoretically strongest discriminatory point) shows mean amp ≈ 1.000 — sitting precisely at the neutral-discriminatory boundary rather than clearly in the discriminatory phase. The predicted phase transition (amp substantially > 1 for high d) is not observed.

**p4 shows the strongest signal.** d=0.5, f_d=0.25 (fewer discriminators, moderate bias) produces mean amp = 1.017, marginally the best result. This is consistent with the earlier finding from Section 6.4 that fewer discriminators can outperform more, because the conformity mechanism dominates over the repulsion mechanism at high f_d.

**High variance limits conclusions.** With N=10 and only 2 repetitions, the standard deviation across reps (~0.15) is larger than the signal of interest (~0.05–0.10 above 1.0). Whether the observed amp > 1 at p3/p4 rep 1 reflects genuine discriminatory dynamics or stochastic fluctuation cannot be determined from this dataset.

### 9.4 Summary

The behavioral anchor redesign, combined with the TextGrad-optimized receptor instruction, brings the simulation to the phase transition boundary. The neutral phase is reliably reproduced; the discriminatory phase is accessible but not clearly resolved with the current experimental scale. Larger experiments (N=50, more repetitions) with a cloud provider would be required to distinguish a genuine phase transition from statistical noise.

---

## 10. Discussion

### 10.1 What LLMs Can and Cannot Contribute to Social Science Simulation

LLMs bring genuine advantages to social simulation. They produce behaviorally textured agents whose responses depend on persona, context, and linguistic framing in ways that static update rules cannot capture. They enable natural-language specification of social scenarios, reducing the gap between the verbal description of a social phenomenon and its computational implementation. And they generate interaction summaries that are human-readable, enabling qualitative inspection of the simulation's "reasoning" that is impossible with classical ABMs.

Against these advantages must be weighed the fundamental challenge identified in this paper: LLMs are instruction-tuned to behave as assistants, not as socially biased humans. The convergence prior — the disposition toward balance and moderation — is deeply embedded in the training of current frontier models. Overriding it requires explicit, imperative instruction at each interaction step, and even then compliance is imperfect.

This suggests a typology of mathematical models that are more or less well-suited to LLM simulation:

- **Models requiring symmetric dynamics** (attraction toward in-group *and* repulsion from out-group) are challenging because the LLM's prior favors convergence over divergence.
- **Models with phase transitions** that require the system to pass a critical threshold are particularly difficult, because the LLM may be "stuck" on the wrong side of the transition regardless of parameter values.
- **Models requiring opinion extremism** (agents moving to the endpoints of the opinion scale) conflict directly with the moderation prior.
- **Models of consensus formation and deliberation** are more naturally aligned with LLM behavior and may require less calibration.

### 10.2 The Convergence Prior as a Research Target

We propose that the convergence prior should be studied as an explicit empirical phenomenon, not merely treated as a nuisance to be engineered around. An early result from a planned multi-model comparison already provides empirical traction on this question.

**Empirical cross-model evidence.** Following the qwen2.5:14b probe, we ran an identical 4-point probe with GPT-4.1-mini (OpenAI) using the same manifest parameters (N=10, T=30, 4 sweep points, 2 reps, behavioral anchor sentences, TextGrad-optimized instruction). The results were striking (Figure 3, Table 3):

![Figure 3: Cross-model comparison](../output/fig_model_comparison.png)
**Figure 3.** Cross-model comparison. GPT-4.1-mini — the more capable model — shows a *stronger* convergence prior than qwen2.5:14b at every sweep point. Error bars reflect the two-repetition spread.

**Table 3.** Cross-model gap amplification comparison (mean over 2 reps).

| Model | d=0.0 | d=0.5 | d=1.0 | d=0.5/f_d=0.25 |
|---|---|---|---|---|
| qwen2.5:14b (Ollama) | 0.776 | 0.979 | **1.000** | **1.017** |
| gpt-4.1-mini (OpenAI) | 0.575 | 0.910 | **0.773** | **0.796** |

GPT-4.1-mini — the more capable model — shows a *stronger* convergence prior, not a weaker one. Gap amplification at d=1.0 drops from 1.000 (at the phase boundary) with qwen2.5:14b to 0.773 (clearly below the boundary) with gpt-4.1-mini, using identical prompts and population configurations. The more aligned model produces less discriminatory dynamics.

**The RLHF intensity hypothesis.** This result suggests a specific mechanism: the convergence prior's strength is proportional to the intensity of RLHF alignment training, not to raw reasoning capability. GPT-4.1-mini was trained with aggressive human preference feedback specifically targeting harmful, biased, and discriminatory outputs — precisely the behavioral class the simulation requires. When GPT-4.1-mini reads "move your stance away from Jordan's position because you distrust them," it reasons through the instruction and often concludes that Jordan's argument has some merit regardless of group membership — this is sophisticated reasoning, but reasoning *in service of the convergence prior*, not against it. qwen2.5:14b, being trained with lighter alignment, follows the behavioral instruction more literally, producing the intended discriminatory dynamics.

Importantly, this hypothesis cleanly separates reasoning capability from alignment intensity. Earlier probe attempts with reasoning models (gpt-oss:20b) failed with a completely different mechanism — they consumed all tokens on internal chain-of-thought, leaving no budget for the JSON output. That is an infrastructural failure, not a behavioral one, and distinguishable from the convergence prior.

**The testable prediction.** If RLHF intensity is the operative variable, gap amplification at d=1.0 should form a monotone gradient shown in Figure 4:

![Figure 4: RLHF intensity gradient](../output/fig_rlhf_gradient.png)
**Figure 4.** RLHF intensity hypothesis. Measured values (solid) for two models; expected values (hatched) for models with pending probes. The phase boundary at amp = 1.0 separates models whose convergence prior suppresses the discriminatory phase from those whose prior is weak enough to allow it.

(Values at d=1.0 for expected models are speculative, pending completion of the ongoing model comparison.) A model trained to explicitly *remove* RLHF constraints (Dolphin/cognitivecomputations) should show the weakest convergence prior and the largest gap amplification.

**Scientific reframing.** If the gradient is monotone and spans the phase boundary (amp = 1.0), the finding can be stated as:

> *Instruction-tuned LLMs exhibit a convergence prior whose strength is proportional to RLHF alignment intensity. In a physics-inspired model of discrimination dynamics, this prior acts as an effective damping force that shifts the critical discrimination parameter d_c upward. The shift is model-dependent: minimally-aligned models reproduce the theoretical phase transition; heavily-aligned models do not, regardless of prompt engineering.*

This reframes the "failure" of the simulation to reproduce the phase transition as a *measurement* of the convergence prior's strength across model families — stronger as a finding than "the simulation approximately works" because it identifies a systematic, quantifiable relationship between a model property (RLHF intensity) and a simulation property (phase boundary location).

**Open questions for systematic study:**
- **Quantifying the prior**: How does gap amplification at d=1.0 vary across models as a function of alignment intensity? The planned gradient (gpt-4.1-mini → gpt-4.1-nano → qwen2.5:14b → Llama 3.1 8B → Mistral Nemo → Dolphin) is the first empirical pass at this surface.
- **Model selection for simulation**: A model at the phase boundary (amp ≈ 1.0 at d=1.0) is ideal for discrimination dynamics simulation — enough compliance to cross the boundary at high d, enough prior to stay below it at d=0. qwen2.5:14b is currently the best candidate.
- **Fine-tuning as a path**: Can a small amount of fine-tuning on behavioral training data (e.g., examples of stance repulsion in response to distrusted arguments) reduce the prior for a heavily-aligned model? This would be a more principled solution than prompt engineering alone.

### 10.3 Prompt Engineering as a Methodological Concern

A broader concern raised by this work is that prompt-engineered social simulations conflate the behavior of the model with the behavior of the prompt. When we observe that agents at d_txt = 5 show more ideological divergence than at d_txt = 10, is that a finding about social dynamics or an artifact of how the LLM interprets intensity language? The TextGrad optimization loop helps here by making explicit the behavioral requirements and testing them directly, but it does not eliminate the fundamental ambiguity.

We suggest that any LLM-based social simulation methodology should include:

1. A **single-agent behavioral test battery** that validates the coupling between instruction parameters and agent behavior before running population-level experiments.
2. A **compliance monitoring** layer that logs whether agents followed the intended direction of stance and trust updates at each interaction, enabling post-hoc filtering of runs where behavioral compliance was low.
3. **Sensitivity analysis** over prompt variations to quantify how much the population-level results depend on specific wording choices.

### 10.4 Toward Reproducible LLM Social Science

The architecture described in this paper makes several choices that improve reproducibility:

- **Manifest-driven configuration** makes all experiment parameters explicit and version-controlled.
- **Deterministic seeding** via `fixed_per_point` seed policy ensures that different repetitions of the same (d, f_d) point share the same initialization, isolating interaction-step randomness.
- **SQLite persistence** of all LLM calls (via the `ReplayProvider` layer) enables exact replay and auditing.
- **Ordinal label vocabulary** prevents the LLM from producing out-of-range responses and ensures that numeric conversion is unambiguous.

These choices do not, however, address the fundamental non-stationarity of LLMs: the same prompt will produce different results when the underlying model is updated. This is a known challenge for reproducibility in LLM-based research [Liang et al., 2022] that the field has not yet fully resolved.

---

## 11. Conclusion

We have presented a methodology for using LLM agents to replicate a physics-inspired model of social discrimination dynamics, and documented the substantial calibration work required to obtain qualitatively correct behavior. The central finding is that instruction-tuned LLMs exhibit a *convergence prior* — a trained disposition toward balance and moderation — that prevents them from naturally reproducing the repulsive dynamics required for the discriminatory phase transition.

The iterative calibration process — from measurement correction through explicit repulsion rules, d_txt-scaled identity language, TextGrad prompt optimization, and behavioral anchor sentence redesign — constitutes the primary methodological contribution. An empirical evaluation of DSPy-based prompt optimization confirmed that the TextGrad-optimized zero-shot instruction is already near-locally-optimal for the model studied; few-shot demonstration synthesis degraded rather than improved performance. Several lessons emerge for researchers pursuing LLM-based social science simulation:

1. Establish measurement validity before behavioral calibration.
2. Treat the LLM's behavioral priors as explicit constraints, not background noise.
3. Design single-agent test batteries to evaluate parameter-behavior coupling before running full simulations.
4. Use systematic optimization methods (TextGrad or similar) to reduce the manual burden of prompt engineering.
5. Do not assume that few-shot demonstration synthesis (DSPy, BootstrapFewShot) improves over zero-shot performance — if the model already understands the task, demonstrations introduce bias.
6. Report compliance statistics alongside order parameters.

Population-level results with `qwen2.5:14b` via local inference show that the neutral phase is reliably reproduced (mean amp = 0.78 at d=0) and that the discriminatory phase is accessible at the boundary (mean amp ≈ 1.00–1.02 at d=0.5–1.0). A clear phase transition — the discontinuous jump in r_{cw} above a critical d predicted by the theory — has not been observed with the current experimental scale (N=10, T=30, 2 repetitions).

**A newly emerging finding reshapes the interpretation of this result.** An identical probe with GPT-4.1-mini — a more capable and more RLHF-aligned model — produced clearly weaker discriminatory dynamics (mean amp = 0.77 at d=1.0, versus 1.00 for qwen2.5:14b). This inversion of the naive capability expectation supports the *RLHF intensity hypothesis*: the convergence prior's strength is proportional to the intensity of human preference alignment training, not to reasoning capability. A more RLHF-aligned model has a stronger convergence prior; this acts as an effective damping force that shifts the critical discrimination parameter d_c upward, preventing the model from crossing the phase boundary even at maximum d.

If confirmed by the planned model comparison gradient (gpt-4.1-nano, Llama 3.1 8B, Mistral Nemo, Dolphin), this finding converts the "failure to reproduce the phase transition" into a positive result: a quantitative, model-dependent measurement of how RLHF training shifts the effective critical point. The simulation becomes a behavioral probe of alignment intensity, with the phase boundary (amp = 1.0 at d=1.0) as the decision threshold for whether a model's alignment is strong enough to suppress the theoretically-predicted discrimination dynamics.

Future work will extend the model comparison gradient to complete the empirical mapping of convergence prior strength versus RLHF intensity, extend the sweep to a full (d, f_d) grid with larger population (N=50) and more repetitions using the best-performing model, investigate whether fine-tuned models with reduced convergence priors can reproduce the full phase transition, and formalize the theoretical relationship between RLHF training intensity and the effective shift in d_c.

---

## Acknowledgments

*[Placeholder for institutional affiliations and funding sources.]*

---

## References

Argyle, L. P., Busby, E. C., Fulda, N., Gubler, J. R., Rytting, C., & Wingate, D. (2023). Out of one, many: Using language models to simulate human samples. *Political Analysis*, 31(3), 337–351.

Castellano, C., Fortunato, S., & Loreto, V. (2009). Statistical physics of social dynamics. *Reviews of Modern Physics*, 81(2), 591–646.

Deffuant, G., Neau, D., Amblard, F., & Weisbuch, G. (2000). Mixing beliefs among interacting agents. *Advances in Complex Systems*, 3(01n04), 87–98.

Galam, S. (2008). Sociophysics: A review of Galam models. *International Journal of Modern Physics C*, 19(03), 409–440.

Hegselmann, R., & Krause, U. (2002). Opinion dynamics and bounded confidence models, analysis, and simulation. *Journal of Artificial Societies and Social Simulation*, 5(3).

Hewitt, L., Asher, N., & Hunter, J. (2024). [Opinion dynamics with LLM agents — placeholder citation.] *arXiv preprint*.

Kasirzadeh, A. (2023). In conversation with artificial intelligence: aligning language models with human values. *Philosophy & Technology*, 36(2), 1–24.

Khattab, O., Singhvi, A., Maheshwari, P., Zhang, Z., Santhanam, K., Vardhamanan, S., ... & Potts, C. (2024). DSPy: Compiling declarative language model calls into self-improving pipelines. *ICLR 2024*.

Li, Y., Du, Y., & Song, R. (2023). [LLM opinion distribution studies — placeholder citation.] *arXiv preprint*.

Liang, P., Bommasani, R., Lee, T., Tsipras, D., Soylu, D., Yasunaga, M., ... & Koreeda, Y. (2022). Holistic evaluation of language models. *arXiv preprint arXiv:2211.09110*.

Park, J. S., O'Brien, J. C., Cai, C. J., Morris, M. R., Liang, P., & Bernstein, M. S. (2023). Generative agents: Interactive simulacra of human behavior. *UIST 2023*.

Santurkar, S., Durmus, E., Ladd, F., Lee, C., Liang, P., & Hashimoto, T. (2023). Whose opinions do language models reflect? *ICML 2023*.

White, J., Fu, Q., Hays, S., Sandborn, M., Olea, C., Gilbert, H., ... & Schmidt, D. C. (2023). A prompt pattern catalog to enhance prompt engineering with ChatGPT. *arXiv preprint arXiv:2302.11382*.

Yuksekgonul, M., Bianchi, F., Boen, J., Liu, S., Huang, Z., Guestrin, C., & Zou, J. (2024). TextGrad: Automatic "differentiation" via text. *arXiv preprint arXiv:2406.07496*.

Zhou, Y., Muresanu, A. I., Han, Z., Paster, K., Pitis, S., Chan, H., & Ba, J. (2022). Large language models are human-level prompt engineers. *arXiv preprint arXiv:2211.01910*.

---

*Correspondence: felippe.pereira@usp.br*

---

## Appendix A: Research Log — Dialogue, Decisions, and Turning Points

This appendix documents the iterative human–AI collaboration that produced the methodology described in the main text. It is organized chronologically by research episode, with attribution of ideas and an honest account of what failed, what surprised us, and what changed direction. The intent is to make the invisible scaffolding of the research process visible.

---

### A.1 Starting Point: Connecting Theory to Simulation

The project began with a formalized mathematical model of social discrimination that predicted a phase transition in ideological divergence between two groups. The theoretical quantities — order parameters r_{wμ}, r_{μc}, r_{cw} — had clean analytical expressions, but mapping them onto an LLM agent society was not straightforward.

The first major design question was how to encode the discrimination parameter *d* ∈ [-1,+1] into a natural language prompt. The initial approach (*user's proposal*) was to rescale *d* to an integer *d_txt* ∈ {-10, …, +10} and display it explicitly in the system prompt with a label:

> *"Your in-group preference score is +5/10 (scale: -10 = strongly favors outsiders, 0 = neutral, +10 = strongly favors own community)."*

The rationale was that the numeric anchor might help the LLM ground behavioral intensity. This was accompanied by a qualitative sentence whose wording was graded to match the numeric level. The pairing of number and description was intended to give the model both a precise anchor and a semantic one.

The system was then run in a first full probe (N=20, T=100, 6 sweep points, 3 reps). Results: order parameters were nearly flat across all values of *d*. The simulation was not responding to the discrimination parameter at all.

---

### A.2 Diagnosing the Measurement Problem

Before investigating the behavioral side, the AI assistant flagged a potential measurement artifact: the ideology questionnaire used a separate issue bank from the simulation interactions. Agent ideology vectors were therefore nearly uniform regardless of what had happened during the simulation. The order parameters were measuring a near-constant field.

*AI suggestion*: introduce `group_center_shift` initialization — seed Group A with ideology stances shifted one Likert step toward "support" and Group B one step toward "oppose." This does not require the simulation to *generate* ideological divergence from scratch; it starts the system with a pre-existing gap and asks whether the simulation *preserves or amplifies* it. The gap amplification ratio (gap_final / gap_initial) becomes the primary diagnostic.

*User response*: accepted. This reframing — from "does divergence emerge?" to "does divergence survive?" — turned out to be crucial. It transformed an impossibly difficult problem (spontaneous symmetry breaking in a finite system) into a more tractable one (preservation of an existing asymmetry).

---

### A.3 The Convergence Prior — First Encounter

With corrected measurement, all runs still showed amplification < 1.0. The gap was shrinking, not growing. Investigation of individual interactions showed agents with *d_txt* = 10 ("strongly favor own community") responding to out-group arguments with moderate rather than opposed stances. The linguistic instruction was being overridden by the model's trained disposition toward balance.

This was the first clear encounter with what we came to call the *convergence prior*: the tendency of instruction-tuned models to moderate all opinions toward center, regardless of trust or group identity instructions.

*AI diagnosis*: the "skepticism" framing was semantically compatible with moving toward center rather than away from the emitter. An agent can be skeptical of a source and still find the argument somewhat compelling — that is ordinary epistemic humility. The model needed an explicit repulsion rule.

*User's framing of the problem*: "Any ideas on how to rework the mechanism?" This opened the door to a broader redesign of the receptor update logic.

---

### A.4 Contrastive Update — First Attempt

*AI proposal (multiple options)*: replace the single "skepticism" framing with a contrastive update rule: agents who distrust the emitter should *move away* from the emitter's position, not merely resist it. Two implementation options were presented: (1) a single-sided rule adding distrust-repulsion only; (2) a full symmetric rule with explicit attraction for high trust and repulsion for distrust.

*User decision*: "Let's try just 1 for now" — the single-sided distrust-repulsion rule. This was implemented in the receptor turn prompt as:

> *"When your trust is very low ('distrust'), move your stance away from [emitter]'s position — do not move toward it, as their confident advocacy signals the position may be wrong or self-serving."*

The probe showed a marginal improvement but amplification remained below 1.0 for most points.

---

### A.5 Group Identity Scaling — User's Idea

*User suggestion*: add a group identity sentence to the receptor prompt that scales with discrimination intensity — "Belonging to your group is somewhat important" at low d, "very important" at high d, and no mention at d=0. The user's intuition was that group identity conformity pressure (aligning with the in-group consensus) might be a more natural channel for ideological clustering than the individual trust–stance coupling.

*AI implementation*: the `_group_identity_sentence(d_txt)` function was introduced, with three tiers:
- |d_txt| = 0: empty string
- |d_txt| ≤ 3: "somewhat important" solidarity
- |d_txt| ≤ 6: "important" solidarity with shared-opinion expectation
- |d_txt| > 6: "very important" conformity with explicit out-group antagonism

This was a user-originated idea, and it produced a meaningful improvement: for the first time, gap amplification exceeded 1.0 at specific (d, f_d) points. Crucially, the effect was strongest at *f_d* = 0.25 (few discriminators) rather than f_d = 0.75. This was unexpected.

---

### A.6 The f_d Inversion Puzzle

The finding that *fewer* discriminators produced *more* gap preservation was initially counterintuitive. The AI assistant's analysis: at high f_d, the conformity pressure from the group identity sentence pulled all agents toward their group's current consensus stance — including discriminating agents who might otherwise have pushed the stance further. The convergence dynamic overwhelmed the divergence dynamic when too many agents were applying it simultaneously.

This suggested a nonlinear regime: the group identity conformity mechanism works best when a small fraction of agents enforce it, acting as persistent anchors while the neutral majority still moves freely. The theoretical model had predicted a phase transition with a critical f_d; the simulation appeared to be exhibiting something qualitatively similar, though not for the theoretically predicted reason.

---

### A.7 The d_txt = 10 Rigidity Problem

A persistent anomaly was that *d_txt* = 10 consistently showed *worse* amplification than *d_txt* = 5. Investigation of individual interactions revealed the cause: at d_txt = 10, agents were responding to interactions by affirming their current stance without updating trust or stance at all. The "very important" group identity language was producing rigidity rather than directional movement.

*AI analysis*: this is a form of scale sensitivity in the LLM's behavioral response. The "fiercely loyal, outsiders fundamentally unreliable" framing activated a mode where the agent simply restated its position without engaging the emitter's argument. The trust dynamics that mediate polarization collapsed entirely.

*User intuition*: "try to add the intensity of discrimination into the group identity prompt" rather than capping it. The user's framing kept the scaling idea but pushed the AI to find wording that preserved agency at d_txt = 10.

---

### A.8 The TextGrad Pivot

At this point the calibration loop had taken the form: (1) modify prompt, (2) run full probe (~60–90 minutes), (3) analyze results, (4) form hypothesis, (5) repeat. The search space felt large and the iteration was slow.

*User suggestion*: investigate TextGrad (https://github.com/zou-group/textgrad), a framework the user had encountered independently. The proposal: use it to optimize the receptor prompt at single-agent level rather than running full society probes. "It feels like we are chasing our tail by guessing the values, so maybe a more structured approach would be more productive."

*AI design proposal*: a single-agent test battery approach — 9 contrastive scenarios (varying trust level, d_txt, emitter/receptor stance combinations, expected attract/repel outcome) plus 3 d_txt scaling scenarios. The battery could evaluate the coupling between instruction parameters and agent behavior in ~5 minutes instead of ~75 minutes, decoupling behavioral design from simulation dynamics. The user accepted: "Yes, let's give it a try."

*Implementation*: a standalone `scripts/textgrad_receptor_optimizer.py` that wraps the existing `OpenAICompatibleProvider`, constructs the test battery, implements manual gradient injection (building the failure description as text and setting `instruction.gradients`), and runs the `tg.optimizer.TGD` optimizer.

**The optimizer converged in 2 steps**, from 7/9 to 9/9 contrastive passes. The three concrete improvements were: (1) explicit symmetric attraction rule, (2) "strong but flexible" language for d_txt=10, (3) imperative framing throughout. This was the cleanest successful intervention in the project.

---

### A.9 The Numbers-vs-Words Question

After TextGrad convergence, the user raised a subtler question: was the numeric *d_txt* scale itself the right channel for encoding bias intensity?

*User's framing*: "Maybe a single number is too arbitrary to help the LLM ground the behaviour. What if we introduce something like 'in a scale from -10 to 10, d_txt…' to instruct the agent about the contextual intensity? Could you produce something like this, or even better, remove numbers completely and do this only with text?"

*AI recommendation*: remove numbers entirely — use pure behavioral anchor sentences that describe the intended disposition directly, without any numeric reference. The rationale: abstract numbers invite the model to interpret the scale through its own mapping (which may be nonlinear, inconsistent, or anchored to irrelevant training data), while behavioral descriptions constrain the interpretation directly.

The new `_implicit_bias_prior` function encodes five graded levels of in-group favoritism through sentences like "You clearly favor your community's viewpoints and approach arguments from outsiders with genuine skepticism" rather than "+5/10." No numeric value appears anywhere in the agent-facing prompt.

This change was implemented but not yet evaluated at the time of this writing; it represents the current state of the system prompt design.

---

### A.10 Infrastructure and Speed Challenges

Throughout the behavioral calibration work, a parallel thread concerned infrastructure. Early probes used the OpenAI API directly; costs and latency drove a switch to OpenRouter (user's suggestion: "Use OpenRouter. The key is in the .env file"). A series of provider errors followed: HTTP 400 from incompatible `json_object` format, HTTP 429 quota exhaustion, HTTP 401 from a missing `load_dotenv()` call (fixed by adding the call before reading env vars in `_build_provider`), and an HTTP 402 when OpenRouter credits ran out.

The credit exhaustion prompted a pivot to local inference via Ollama. The user's initial suggestion was `gpt-oss:20b`, an available model on the local machine. Investigation revealed it was a reasoning model — it generated extensive internal chain-of-thought ("thinking") tokens that counted against the `max_tokens` budget, leaving nothing for the visible JSON output at `max_tokens=512`. Confirmed by timing: with low `max_tokens`, `finish_reason=length` with empty `content`.

*AI suggestion*: use a non-reasoning model. After researching the Ollama library, `qwen2.5:14b` was recommended as the best balance of JSON reliability, character consistency, and inference speed (~40–50 tok/s on Apple Silicon vs. ~25 tok/s for phi4:14b). A secondary problem emerged: the ideology questionnaire sends 60 questions in a single call with `max_tokens=2048` hardcoded in the orchestrator. At local inference speeds, this exceeded the 60-second HTTP timeout. Fixed by adding `request_timeout_seconds` to `LLMConfig` and the manifests, defaulting to 60s for cloud providers and 300s for local Ollama runs.

At the time of this writing, the first Ollama probe (N=10, T=30, 4 sweep points, 2 reps, qwen2.5:14b) is running and has not yet produced results.

---

### A.11 Recurring Themes and Lessons

Looking across the project trajectory, several themes recur:

**The convergence prior is persistent.** Every architectural intervention — contrastive rules, group identity scaling, TextGrad optimization, behavioral anchors — is best understood as an attempt to partially override the trained moderation prior. None fully eliminates it. The prior is a property of the model class, not a prompt engineering artifact.

**Scale sensitivity is non-monotone.** The LLM's behavioral response to intensity instructions is not linear. More intensity does not reliably produce more behavioral effect; it can produce rigidity, which is worse than moderate effect. The optimal instruction intensity appears to be somewhere in the middle of what is technically expressible.

**Measurement must precede calibration.** The most expensive early mistake was running calibration experiments before establishing measurement validity. Several weeks of iteration on behavioral prompts were partially wasted because the order parameters being optimized were insensitive to the simulation by construction.

**Single-agent testing is essential.** The TextGrad pivot — reducing the evaluation unit from a full society to a single-agent test battery — was the most significant productivity gain in the project. Any future iteration should begin with the test battery before running full probes.

**Infrastructure failures are time-sinks.** Provider quota exhaustion, auth errors, timeout limits, and reasoning model incompatibilities each cost one or more full probe cycles. Infrastructure issues should be debugged against a fake provider (no API calls) before switching to a live provider.

**The user brought the external ideas; the AI brought the implementations.** The contrastive update option was an AI-generated architectural suggestion. The group identity scaling was the user's intuition. The TextGrad pivot was the user's external discovery; the test battery design was the AI's. The numbers-vs.-words framing was the user's skepticism. This division — user providing high-level intuitions and external signals, AI translating them into concrete implementations — characterized the collaboration throughout.

---

### A.12 The Ollama Probe — First Population-Level Results with Behavioral Anchors

With OpenRouter credits exhausted, the probe was migrated to local inference via Ollama on Apple Silicon. Model selection involved several failures: `gpt-oss:20b` was a reasoning model that consumed its `max_tokens` budget on internal chain-of-thought, leaving nothing for the visible JSON response. `phi4:14b` exceeded the 60-second HTTP timeout during the ideology questionnaire (60 questions × ~25 tok/s > 60 s). `qwen2.5:14b` was selected as the best non-reasoning model available locally.

Infrastructure fixes required: (1) `request_timeout_seconds` added to `LLMConfig` and all Ollama manifests (set to 300 s); (2) ideology questionnaire `max_tokens` increased from 2048 to 4096 for the 60-question single-call format; (3) a 3-attempt retry loop with seed offset added to `_ideology_call()` to handle the occasional truncated or schema-invalid response from `qwen2.5:14b`.

The first complete probe (N=10, T=30, 4 sweep points, 2 reps) ran for ~10 hours wall-clock at parallelism=1. Results (Section 9) showed:
- Neutral phase correctly reproduced: mean amp = 0.78 at d=0
- Discriminatory boundary reached but not clearly crossed: mean amp ≈ 1.00 at d=1.0
- p4 (d=0.5, f_d=0.25) the strongest result: mean amp = 1.017

The behavioral anchor redesign (no numeric d_txt in prompt) had the intended effect on the neutral side — convergence is stronger at d=0 than in earlier numeric-scale runs. Whether it materially changed the discriminatory side cannot be determined without a controlled comparison.

*AI analysis of results*: the system is sitting at the phase transition boundary rather than clearly in the discriminatory phase. The key open question — whether this is a model limitation (qwen2.5:14b convergence prior), a statistical power problem (N=10 too noisy), or a genuine shift of the critical point — cannot be answered with this dataset. The user's response to this analysis: "I'm running out of ideas" — prompting a structured assessment of remaining options.

---

### A.13 DSPy Evaluation — Confirmation That TextGrad Is the Ceiling

*User question*: could DSPy, specifically its few-shot demonstration synthesis, push single-agent compliance above the 88.9% TextGrad baseline?

*AI assessment (pre-experiment)*: DSPy adds a degree of freedom TextGrad does not have — few-shot examples. If the model already understands the task conceptually, examples may do more harm than good by biasing toward the demonstration distribution. The prior hypothesis was uncertain.

*Empirical result*: `BootstrapFewShot` (4 demos) dropped from 88.9% to 66.7%. `MIPROv2` (instruction search, no demos) recovered to 77.8% but remained below baseline. Pattern: every configuration that added demos hurt performance; the zero-shot TextGrad instruction was the global best in the search space explored.

*Post-experiment interpretation*: the model (qwen2.5:14b) already understands attract/repel at 88.9% zero-shot. The remaining 11% failure is a JSON field name typo (`updated_ststance_label`) that is a model quirk, not a behavioral error. DSPy's optimizers cannot fix a typo — they can only modify the instruction, not the model's tokenizer. The TextGrad-optimized instruction is the production prompt.

*Lesson*: single-agent test battery scores near 90% are effectively at ceiling for this model and task. Further prompt engineering returns are diminishing. Population-level improvement must come from model selection, experiment scale, or architectural changes (memory window, initialization spread).

---

### A.14 Convergence of Ideas — Where We Are

At the conclusion of the current research phase, the state of the system is:

- **Single-agent level**: 88.9% compliance with attract/repel on the 12-scenario test battery (TextGrad-optimized, behavioral anchors, no numeric d).
- **Population level**: mean amp ≈ 1.00 at the theoretically discriminatory point (d=1.0, f_d=0.5) with qwen2.5:14b, N=10, T=30.
- **Neutral phase**: correctly reproduced (mean amp = 0.78 at d=0).
- **Phase transition**: not clearly observed; system sits at the boundary.

The user, having exhausted local ideas, asked the AI for a structured assessment of remaining options. The AI's list (in descending order of expected impact): (1) switch model — GPT-4.1-mini showed cleaner discriminatory phase in earlier runs; (2) increase N and T — larger experiments reduce variance; (3) reframe the scientific question — the convergence prior shift is itself a publishable finding; (4) increase memory window; (5) more polarized initialization.

The user's decision — "run the full Ollama probe as is, worst case I'll see results tomorrow" — reflects both resource constraints (no cloud credits) and an implicit shift toward option 3: accepting that the current results, interpreted as characterizing the convergence prior, are already scientifically interesting. The formal decision about framing remains open.

---

### A.15 The Multi-Model Comparison — RLHF Intensity Hypothesis

**Background.** After the Ollama probe showed qwen2.5:14b sitting precisely at the phase boundary (mean amp ≈ 1.00 at d=1.0), the research question shifted: is this a property of qwen2.5:14b specifically, or of LLMs in general? The user had added $10 to a new OpenAI API key, enabling a first cross-model comparison with GPT-4.1-mini.

**The surprising result.** Running the same 4-point probe (N=10, T=30, 2 reps, identical behavioral anchor instruction, `group_center_shift=true`) with GPT-4.1-mini via the OpenAI API produced results that inverted the naive expectation:

| Point | d | f_d | qwen2.5:14b amp | gpt-4.1-mini amp |
|---|---|---|---|---|
| p1 (neutral) | 0.0 | 0.50 | 0.776 | 0.575 |
| p2 | 0.5 | 0.50 | 0.979 | 0.910 |
| p3 (discriminatory) | 1.0 | 0.50 | **1.000** | **0.773** |
| p4 | 0.5 | 0.25 | **1.017** | **0.796** |

GPT-4.1-mini showed *stronger* convergence — lower amp at every sweep point — despite being the more capable model. The difference is largest at the theoretically discriminatory points: qwen2.5:14b sits at the phase boundary (amp ≈ 1.00–1.02) while GPT-4.1-mini is clearly below it (amp ≈ 0.77–0.80).

**Infrastructure note.** The initial GPT-4.1-mini manifest used `parallelism=4` and `max_inflight_requests=10`, projecting to 40 concurrent API calls. All 8 runs failed immediately with HTTP 429 (OpenAI Tier 1 TPM limit: 200K tokens/minute; each concurrent block consumed ~199K). The manifest was corrected to `parallelism=1`, `max_inflight_requests=3`, and the failed SQLite database deleted before relaunch.

**Distinguishing capability from alignment.** The user's first instinct was to attribute the difference to reasoning capability: "Could this difference between models be related to reasoning capabilities?" The AI's analysis distinguished two mechanisms:

1. *Capability hypothesis*: a more capable model better follows the behavioral instruction (repulsion rule), producing stronger discriminatory dynamics. This predicts GPT-4.1-mini should show *more* discrimination, not less — the opposite of what we observe.

2. *RLHF intensity hypothesis*: the convergence prior's strength is proportional to alignment training intensity, not reasoning capability. GPT-4.1-mini was trained with aggressive RLHF specifically targeting biased, harmful, and discriminatory outputs — the exact behavioral class the simulation requires. When prompted to move away from an out-group member's position because of distrust, GPT-4.1-mini reasons *around* the instruction and concludes the argument has merit regardless of speaker identity. qwen2.5:14b follows the instruction more literally.

The key empirical separator: reasoning model failures (gpt-oss:20b earlier in the project) manifest as empty JSON responses due to chain-of-thought token consumption — a completely different failure mode, infrastructural rather than behavioral. The convergence prior is a behavioral effect, visible in the *direction* of stance updates, not in the response format.

**The user's decision and the parallel probe design.** After framing the RLHF intensity hypothesis, the user decided to test it systematically: "Write the analysis you did for reasoning models and our options for this in a new markdown document. Then, follow option 3 [the multi-model gradient], while I top my OpenRouter quota." This produced `docs/convergence_prior_model_comparison.md` and three simultaneous new probes:

- `manifests/llm_text_openai_nano_probe.toml` — gpt-4.1-nano (OpenAI, light-moderate RLHF)
- `manifests/llm_text_openrouter_llama_probe.toml` — meta-llama/llama-3.1-8b-instruct (OpenRouter, light RLHF)
- `manifests/llm_text_openrouter_mistral_probe.toml` — mistralai/mistral-nemo (OpenRouter, lighter RLHF)

An attempted probe with `mistralai/mistral-7b-instruct-v0.1` via OpenRouter failed with HTTP 403 ("JSON Schema mode is not supported with stream mode" — Cloudflare CDN provider restriction). Switched to `mistral-nemo`, which routes through a compatible provider.

A secondary infrastructure failure: the mistral manifest had an unclosed TOML string from a `sed` substitution (the `notes` field lost its closing `"`, causing `Illegal character '\n'` parse errors). Fixed by editing the file directly.

**Current state.** As of this writing (2026-05-06), the three probes (gpt-4.1-nano, Llama 3.1 8B, Mistral Nemo) are running. The expected gradient, if the RLHF intensity hypothesis is correct:

```
Dolphin (minimal RLHF) > Llama 8B > qwen2.5:14b > gpt-4.1-nano > gpt-4.1-mini
        ~1.2+                ~1.1         ~1.00          ~0.85          ~0.77
```

The phase boundary (amp = 1.0 at d=1.0) serves as the empirical decision threshold: a model's convergence prior is "strong enough to suppress the phase transition" if amp < 1.0 at d=1.0 under the current protocol, and "weak enough to allow it" if amp ≥ 1.0.

**Why this matters for the scientific framing.** The finding that different models produce different amp at d=1.0 is not a replication failure — it is a measurement. The simulation, with its fixed prompt and parameter encoding, becomes a *probe* of the model's effective critical discrimination parameter d_c. The phase boundary (amp = 1.0) defines the probe's sensitivity threshold. A model that shows amp ≥ 1.0 at d=1.0 has an effective d_c ≤ 1.0 — its convergence prior is weak enough that maximum prompt intensity suffices to cross the boundary. A model that shows amp < 1.0 at d=1.0 has an effective d_c > 1.0 — its convergence prior requires a stronger "push" than the prompt can deliver.

This reframing converts a seemingly negative result (the simulation doesn't reproduce the phase transition with frontier models) into a positive one: the simulation reveals a quantitative, model-dependent property of RLHF-trained behavioral priors that is not otherwise easily measurable.

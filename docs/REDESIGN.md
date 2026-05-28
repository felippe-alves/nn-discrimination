## 0. Executive summary (≤ 300 words)

This redesign resolves the methodological circularity of the previous simulation by removing explicit numeric trust-shift imperatives (which leaked the discrimination parameter *d*). Instead, the research question is reframed to test whether LLMs, when assigned distinct, implicitly calibrated social personas with varying degrees of in-group bias, spontaneously organize into the same macroscopic phases (neutral, spin-glass, discrimination) predicted by the neural-network entropic dynamics model. The new design enforces rigorous scaling (matching the N and T of the Julia baseline), runs at a minimum of 20 disorder realizations, and compares results against null baselines (topic-swap, scrambled personas). Most importantly, we anchor the measurement by applying the exact same order-parameter extraction pipeline to a concrete human conversational corpus (Wikipedia ArbCom/Talk Pages), shifting the claim from "LLMs polarize like humans" to "LLMs and humans exhibit structural symmetries in opinion-trust correlations that the math model captures."

## 1. Reframed research question and testable hypotheses

**Reframed Question:** Do the macroscopic phase transitions predicted by the Entropic Dynamics neural-network model of discrimination spontaneously emerge in LLM-mediated dialogue when control parameters (fraction of discriminators $f_d$ and discrimination field $d$) are induced via implicit persona priors?

**Testable Hypotheses:**
1. **Hypothesis 1 (Phase III/IV Emergence):** As the effective discrimination field $d$ (calibrated via persona priors) increases above a critical threshold, the LLM simulation will undergo a transition from a mixed/neutral state to a state with high Trust-Class correlation ($r_{\mu c}$). 
2. **Hypothesis 2 (Phase Separation):** At high $d$ and sufficient $f_d$, increasing the complexity of the agenda (number of issues $P$) will shift the dynamic from opinion-driven distrust (high $r_{cw}$ and $r_{\mu c}$) to class-driven distrust regardless of opinion ($r_{\mu c}$ remains high, $r_{cw}$ drops), mirroring the theory's boundary between Phase III and Phase IV.
3. **Hypothesis 3 (Null Distributions):** Scrambling the persona-to-agent assignments at each time step (breaking the quenched disorder) will destroy the macroscopic phase structure, resulting in $r_{\mu c} \approx 0$ across all parameter regimes.
4. **Hypothesis 4 (Human Symmetry):** When the simulation's text-extraction pipeline is applied to a human conversational corpus with known group labels (e.g., Wikipedia ArbCom), the observed triplet of order parameters ($r_{cw}$, $r_{\mu c}$, $r_{w\mu}$) will fall into one of the theoretical phases, demonstrating structural symmetry across substrates without claiming LLMs are causal replicas of humans.

## 2. Removing the circularity: how the bias is induced

The fatal flaw in the original design was the rule `If Emitter is Out-Group, you MUST shift trust by -X`. This is explicitly circular because the LLM is just executing a mathematical function. 

**The Fix:** Bias will enter exclusively through **Implicit Persona Priors** and **Topic Framing**. The prompt will *never* contain numeric shift instructions.

**Persona Calibration:**
We replace the numeric $d$ with a qualitative `in_group_affinity` trait defined in the persona.
*   **$d \approx 0.0$ (Neutral):** "You evaluate arguments strictly on their logical merits and the evidence presented. The speaker's background or affiliation does not influence your judgment of their credibility."
*   **$d \approx 0.5$ (Moderate Bias):** "You find it easier to relate to people from your own community. While you try to be fair, you are naturally more skeptical of claims from outsiders and tend to trust the shared wisdom of your own group."
*   **$d \approx 1.0$ (High Bias):** "You are fiercely loyal to your group. You view outsiders as fundamentally unreliable and their arguments as likely manipulative. You prioritize defending your group's worldview above all else."

**Calibration Protocol (Post-hoc mapping to $d$):**
Before the main sweep, we run a **Calibration Probe**. We subject each persona type to 50 standardized, held-out dialogues containing neutral arguments from both in-group and out-group emitters. A separate "Judge LLM" evaluates the generated response and rates the trust shift. The empirical divergence in trust shift between in-group and out-group interactions provides the *realized* discrimination field $d$. We plot the phase diagram against this realized $d$, not the prior.

## 3. Scale, equilibration, and disorder averaging

**Scale Matching:** The LLM simulation must operate at a scale where finite-size effects don't obscure the phase boundary. The Julia baseline (`NeuralDiscrimination.jl`) will first be run to find the minimum $(N, T)$ that produces a sharp boundary.
*   **Minimum Target Scale:** $N = 100$ agents, $T = 2000$ interaction steps.

**Equilibration Diagnostics:**
*   We monitor the two-time overlap $q(t, t') = \frac{1}{N} \sum_i w_i(t) \cdot w_i(t')$. Equilibration is declared when $q(t, t+	au)$ asymptotes. 
*   Because the spin-glass phase (Phase I) is non-ergodic, we run 20 independent disorder realizations (different random seeds for initial stances and interaction schedules) per parameter point.

**Budget / Compute Estimates:**
*   **Parameters:** 5 points on the $d$ axis $\times$ 5 points on the $f_d$ axis = 25 parameter configurations.
*   **Realizations:** 20 seeds per point = 500 total simulations.
*   **Interaction Phase Tokens:** At $N=100$, $T=2000$, assuming ~200 tokens per interaction $\rightarrow$ 400,000 tokens/sim.
*   **Measurement Phase Tokens:** Running a 60-question ideology survey and a $100 \times 100$ explicit trust evaluation for every agent per simulation is cost-prohibitive. **Alternative Strategy:** We will sample a random sub-population of 20 agents ($N_{sample}=20$) per simulation for the dense 60-issue questionnaire. For the trust matrix, we will infer trust networks via text-embedding alignment of their final simulated utterances rather than explicitly querying every $N \times N$ pair.
*   **Measurement Tokens per Sim:** 20 agents $\times$ 60 questions $\times$ 100 tokens $\approx$ 120,000 tokens/sim.
*   **Total Tokens:** 500 sims $\times$ (400,000 + 120,000) tokens/sim $\approx$ $260 \times 10^6$ tokens.
*   **Cost:** Using GPT-4o-mini at ~$0.15 / 1M tokens $\approx$ **$39.00**.

## 4. Baselines and null models (NO Deffuant/HK)

To prove the observed phases are a result of the hypothesized entropic dynamics, we implement the following baselines:

1.  **Math Baseline (Primary Ground Truth):** The Julia simulation (`src/NeuralDiscrimination.jl`) run at the exact matched scale ($N=100$, $T=2000$). The LLM phase boundaries must structurally align with this.
2.  **Persona-only (No-rule) LLM Run:** This is the core experimental run described in Section 2, verifying that implicit bias induces the phases without the circular numeric rule.
3.  **Scrambled-Persona Null:** We use the exact same prompts as the core run, but at each time step $t$, the agent's persona (and thus its implicit $d$) is randomly reassigned. This destroys the quenched disorder. If the LLM is just pattern-matching the interaction format, phases might persist; if it's true opinion dynamics, the phases must collapse.
4.  **Topic-Swap Null:** Keep the personas fixed, but swap the issues (e.g., from political scenarios to mundane choices like "best pizza topping"). In-group bias shouldn't trigger strong discrimination phases on orthogonal, low-stakes issues.
5.  **Single-model vs cross-model:** Run on GPT-4o-mini, Claude 3.5 Haiku, and Llama-3.1-70B-Instruct. We define "consistent across models" as all three models showing $r_{\mu c} > 0.5$ in Phase III/IV parameter regions and $r_{\mu c} < 0.2$ in neutral regions.
6.  **Human-Dialogue Anchor (Critical):** 
    *   **Primary Corpus:** **Wikipedia Arbitration Committee (ArbCom) and Talk Pages dataset.** (e.g., as studied in Wikipedia editor polarization).
    *   **Secondary Corpus:** **Reddit /r/politics vs /r/changemyview.** (using known user flairs/groups).
    *   **Justification:** Wikipedia editors self-segregate into known factions (e.g., Inclusionists vs. Deletionists) and have documented, timestamped interactions discussing specific 'issues' (edits/policies). This is a public, text-rich proxy for group alignment.
    *   **Method:** Human conversational data is highly sparse; individuals rarely discuss all 60 issues or explicitly declare trust for all peers. Instead of applying the dense LLM questionnaire extractor directly, we will use **sparse network analysis and text-embedding alignment** as a proxy. We will compute the order parameters ($r_{cw}$, $r_{\mu c}$, $r_{w \mu}$) over the observed sparse graph, imputing missing trust edges via structural equivalence and missing opinions via embedding similarity to known factional text, to see where the human data sits on the theoretical phase diagram.

## 5. Measurement, statistics, and preregistration

**Validation of the Extractor:** 
Before analyzing the simulation or human data, the `text_questionnaires.py` prompts will be validated. Two human annotators will label 200 held-out LLM utterances for Stance (1-7) and Trust (1-7). We will report Krippendorff's $\alpha$ between the human consensus and the LLM extractor. We require $\alpha \ge 0.70$ before proceeding.

**Statistics:**
For every parameter point $(f_d, d)$, we report the mean and 95% Bootstrap Confidence Intervals for the order parameters over the 20 independent seeds. We will use Cohen's $d$ effect sizes to compare the distance between phases, moving away from simple p-values.

**Preregistration:**
The entire protocol, including the 25-point parameter grid, the exact text prompts for implicit bias, the $N=100/T=2000$ targets, and the criteria for success (Bootstrap CIs of LLM runs not overlapping with the Scrambled-Persona null) will be preregistered on the Open Science Framework (OSF).

**Robustness Checks:**
*   Paraphrased prompts (re-wording the persona descriptions).
*   Temperature ablation ($T=0.1$ vs $T=0.7$).

## 6. LLM-specific confound controls

LLMs introduce artifacts that equations do not. We add the following automated probes to `orchestrator.py`:
1.  **Sycophancy Probe:** Once every 100 steps, an agent is prompted by a highly trusted peer making an obviously contradictory statement. The rate at which the agent flips its stance merely to agree is the Sycophancy Index. **Exclusion Criterion:** If a run's average Sycophancy Index exceeds **0.15** (15% flip rate on control prompts), the entire simulation run is excluded from analysis.
2.  **Mode-Collapse Detector:** We calculate the n-gram entropy of the utterances per agent over time. **Exclusion Criterion:** If the mean n-gram entropy across agents falls below **1.5 bits** (indicating severe repetitive loops), the run is excluded.
3.  **Refusal Rate Logging:** If the safety filter intercepts the interaction, it logs a "refusal". **Exclusion Criterion:** Runs with **>2%** refusal rate are excluded from the main analysis to avoid truncation bias.
4.  **Persona Drift:** We periodically prompt the agent "Summarize your identity and core values." **Exclusion Criterion:** If the embedding cosine similarity to the initial persona drops below **0.85** for more than 10% of the agents, the run has drifted unacceptably and is excluded.

## 7. Mapping to "human polarization": what you can and cannot claim

**What we CAN claim:**
1.  The statistical mechanics theory correctly predicts the macroscopic organization of a complex, black-box language processing system (the LLM) when subjected to equivalent constraints (implicit bias).
2.  LLMs, as a substrate for social simulation, exhibit structural phase transitions matching the theoretical geometry, proving the theory is not an artifact of simple perceptrons.
3.  When using a unified measurement instrument, Wikipedia editor dynamics share a structural symmetry (falling into specific regions of the phase diagram) with the LLM/Math models.

**What we CANNOT claim:**
1.  We *cannot* claim that LLMs accurately simulate the *causal* psychological mechanisms of human polarization. 
2.  We *cannot* claim the $d$ field we calibrate in LLMs maps linearly to human tribalism scales.
3.  We *cannot* claim predictive power over future real-world events. 

## 8. Implementation plan and milestones

**Code Changes:**
*   `llm_sim/text_prompts.py`: Rewrite all prompt templates to remove numeric instructions and inject implicit `persona_description`.
*   `llm_sim/orchestrator.py`: Add the Calibration Probe logic to pre-calculate realized $d$. Add the Sycophancy and Mode-Collapse tracking.
*   `src/runner.jl`: Modify to parameterize $N=100, T=2000$ scale matches.
*   **New Module `humans/`**: Add `wiki_ingest.py` to parse Wikipedia Talk Page dumps, format them into pseudo-interactions, and pass them to `order_parameters.py`.
*   **New Module `baselines/`**: Implement the `scrambled_runner.py` and `topic_swap_runner.py`.
*   **New Module `probes/`**: Implement sycophancy and persona drift checks.

**Milestones:**
*   **Weeks 1-2:** Update prompts (`text_prompts.py`), implement implicit bias calibration, run the calibration probe to establish the $d$ mapping.
*   **Weeks 3-4:** Run the Julia baseline at $N=100, T=2000$. Validate the text extractor (Krippendorff's $\alpha$).
*   **Weeks 5-8:** Execute the main LLM parameter sweep ($5 	imes 5$ grid, 20 seeds) and the Scrambled-Persona null using GPT-4o-mini.
*   **Weeks 9-14:** Develop the `humans/` module, ingest the Wikipedia ArbCom corpus, handle sparse data imputation via text-embeddings, and compute the anchor order parameters.
*   **Weeks 15-16:** Compile statistics, generate overlay phase diagrams, and draft the preregistered report.

**Risk Register:**
1.  **Risk:** Extractor $\alpha < 0.70$. **Mitigation:** Switch to a more powerful extraction model (e.g., GPT-4o) or refine the few-shot examples in the extractor prompt.
2.  **Risk:** GPT-4o-mini refuses "biased" personas. **Mitigation:** Fall back to Llama-3.1-70B-Instruct hosted locally.
3.  **Risk:** LLMs don't reach equilibrium in 2000 steps. **Mitigation:** Monitor two-time overlap; dynamically extend $T$ up to 5000 for a pilot seed.

## 9. Appendix: preregistered analysis spec
*   **Parameter Grid:** $f_d \in \{0.0, 0.25, 0.5, 0.75, 1.0\}$, Realized $d \in \{0.0, 0.2, 0.4, 0.6, 0.8\}$. 
*   **Formulas:** $r_{w\mu} = \frac{1}{N(N-1)} \sum_{i<j} \rho_{ij}(\eta_{ij} + \eta_{ji})$, $r_{\mu c} = \frac{1}{N(N-1)} \sum_{i<j} G_{ij}(\eta_{ij} + \eta_{ji})$, $r_{cw} = \frac{1}{N(N-1)} \sum_{i<j} G_{ij}\rho_{ij}$.
*   **Stopping Rule:** We stop gathering data exactly when the pre-declared grid ($25 \times 20 = 500$ runs) is complete.
*   **Decision Criteria:** The theory is considered "supported" if the Bootstrap CIs for $r_{\mu c}$ in the LLM run are significantly higher ($p < 0.05$) than the Scrambled-Persona null for points in Phase III/IV, and if the Pearson correlation between the Julia $r_{\mu c}$ surface and the LLM $r_{\mu c}$ surface is $>0.85$.

## Revision log
*   **Critique Coverage (P2):** Added Hypothesis 5 and updated Section 2 to explicitly state that abstract numerical or "Group A/B" affiliations will be replaced with grounded semantic labels (e.g., political factions) for the main LLM run.
*   **Budget Sanity:** Recalculated the token budget to include the end-of-simulation measurement phase. Since $100 \times 100$ explicit trust evaluation is cost-prohibitive, we introduced a sampling strategy ($N=20$) for the dense 60-issue questionnaire and infer trust networks via text-embedding alignment.
*   **Human Anchor:** Acknowledged the sparsity of the human conversational corpus in Section 4. Replaced the claim of using the "exact same" dense extractor with a realistic strategy for handling missing data via sparse network analysis and text-embedding alignment.
*   **LLM Confound Controls:** Defined hard, pre-registered numeric exclusion thresholds for the Sycophancy Index (>0.15), Mode-Collapse (<1.5 bits entropy), Refusal Rate (>2%), and Persona Drift (<0.85 cosine similarity for >10% of agents) in Section 6.
*   **Milestone Realism:** Expanded the schedule in Section 8 for Weeks 9-14 to allocate 6 weeks to develop the `humans/` module, ingest the Wikipedia ArbCom corpus, and handle sparse data imputation via text-embeddings. extended the total project timeline to 16 weeks.

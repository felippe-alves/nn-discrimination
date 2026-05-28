# REDESIGN_AUDIT

**Verdict:** NEEDS REVISION

**Top issues to fix:**
* **Missing Critique Coverage:** The P2 critique regarding "Semantic Group Labels" (replacing "Abstract Group A/B" with grounded semantic labels) is ignored in the redesign text for the LLM simulation.
* **Missing Measurement Costs:** The token/budget estimates completely omit the heavy cost of the measurement phase at the end of the simulation (extracting 60-issue ideologies and pairwise trust matrices for 100 agents), which will drastically inflate costs and latency.
* **Unrealistic Human Anchor Pipeline:** The plan assumes that the exact same LLM stance/trust extractor used for dense 60-issue questionnaires can be seamlessly applied to sparse Wikipedia Talk Page conversations. This papers over severe missing-data NLP problems.
* **Vague Confound Thresholds:** Confound controls like sycophancy and persona drift lack concrete pre-declared exclusion thresholds (they are only "flagged" or calculated as an index).
* **Unrealistic Schedule:** Weeks 9-10 allocate just two weeks to develop the entire human corpus ingestion and complex NLP extraction pipeline, which is a major standalone research project.

---

## 1. Critique coverage
**WEAK.** The redesign successfully addresses P0 (removing circularity), P1 (finite-size effects), and P2 (increasing statistical repetitions). However, it silently drops the other P2 critique: "Semantic Group Labels". The redesign replaces numeric $d$ with `in_group_affinity` but still implicitly relies on abstract groups rather than committing to semantically grounded groups (like political parties or regional identities) for the main LLM run.

## 2. De-leaking the bias
**PASS.** The qualitative persona priors (e.g., "d ≈ 0.5") are well-graded and plausible. The post-hoc calibration mechanism using a separate Judge LLM and a held-out set of dialogues perfectly resolves the circularity issue without leaking the numeric parameter $d$ back into the simulation prompts.

## 3. Scale justification
**PASS.** Target scales of $N=100$ and $T=2000$ are explicitly justified by anchoring to the Julia baseline's finite-size scaling behavior to ensure a sharp phase boundary. A 5x5 parameter grid with 20 seeds provides sufficient resolution and statistical power.

## 4. Budget sanity
**FAIL.** The budget calculates $30 for 200M tokens based solely on the *interaction phase* ($N=100$, $T=2000$, 200 tokens/interaction). However, it completely ignores the massive *measurement phase*. At the end of each simulation, extracting the ideological weights requires running a 60-question ideology questionnaire on 100 agents, and the trust matrix requires evaluating directed trust across $100 	imes 100$ edges. This oversight means the budget and API latency are severely underestimated by an order of magnitude or more.

## 5. Baselines
**WEAK.** The null models are well thought out: the Scrambled-Persona null rules out formatting pattern-matching, and the Topic-Swap null rules out high-stakes triggers. However, listing the "Persona-only (No-rule) LLM Run" as Baseline #2 is semantically incorrect—this is the primary experimental condition, not a baseline.

## 6. Human anchor
**FAIL.** The proposal to run the "exact same LLM stance/trust extractor" on Wikipedia ArbCom/Talk Pages is highly unrealistic. Simulation agents answer 60 explicit questions to generate a dense ideology vector. Human conversations are sparse; editors discuss isolated issues and rarely express explicit trust scores for every other participant. Calculating dense order parameters ($r_{cw}$, $r_{\mu c}$, $r_{w\mu}$) from this sparse NLP data without severe imputation artifacts is a major unsolved problem that the redesign hand-waves.

## 7. Measurement validation
**PASS.** The validation step is explicit and rigorous. Requiring a Krippendorff's $\alpha \ge 0.70$ between two human annotators and the LLM extractor on 200 held-out utterances before proceeding with the main sweep ensures a reliable measurement instrument.

## 8. Preregistration and decision rules
**PASS.** The decision criteria are concrete and genuinely falsifiable. Requiring non-overlapping Bootstrap CIs against a specific null model (Scrambled-Persona) and a $>0.85$ Pearson correlation with the theoretical Julia surface leaves no room for post-hoc interpretation.

## 9. LLM confound controls
**WEAK.** While the proposed metrics are excellent, the exclusion criteria are loose. "Refusal Rate" has a hard pre-declared threshold (>2%), but "Sycophancy Index" lacks an exclusion threshold, "Mode-Collapse" relies on a vague ">5 times" metric instead of a rigorous entropy bound, and "Persona Drift" is merely "flagged" rather than resulting in trial exclusion.

## 10. Inferential ladder
**PASS.** Section 7 explicitly bounds the inferential claims, actively rejecting causal psychological realism and linear mapping to human tribalism. It correctly restricts the narrative to structural symmetries between the mathematical model and the complex black-box behavior of LLMs.

## 11. Implementation specificity
**WEAK.** The file-level paths are accurate, but the implementation instructions are vague in critical areas. Building the "Calibration Probe" logic requires a standalone evaluation script, not just an addition to `orchestrator.py`. Furthermore, the instruction to "format [Wikipedia dumps] into pseudo-interactions, and pass them to `order_parameters.py`" trivializes massive data-engineering and NLP imputation hurdles.

## 12. Milestone realism
**FAIL.** The schedule is generally sound until Weeks 9-10. Allocating only two weeks to develop the `humans/` module, ingest the Wikipedia ArbCom corpus, solve the sparse-data extraction problem, and successfully compute the order parameters is wildly optimistic. This component alone represents a substantial NLP research project.

---

### Edit Instructions
*   **Section 2/4:** explicitly address the P2 "Semantic Group Labels" critique by stating that the LLM simulation will replace abstract "Group A/B" with grounded semantic labels (e.g., political factions or cultural identities) to test the robustness of the phase boundaries against pre-trained semantic weights.
*   **Section 3:** recalculate the budget and token estimation to include the end-of-simulation measurement phase. If the 60-question/100x100 trust matrix is too expensive, propose an alternative sampling strategy (e.g., measuring a sub-population or using embedding distances).
*   **Section 4/8 (Human Anchor):** acknowledge the sparsity of the human conversational corpus. Instead of claiming to use the "exact same" dense extractor, propose a realistic strategy for handling missing data (e.g., sparse network analysis or proxy text-embedding alignment), or narrow the scope to an already-labeled dataset.
*   **Section 6:** define hard, pre-registered numeric exclusion thresholds for the Sycophancy Index and Persona Drift. State explicitly whether runs exceeding these thresholds will be excluded from the analysis.
*   **Section 8 (Milestones):** expand Weeks 9-10 to at least 4-6 weeks to account for the complexity of the human data ingestion and NLP extraction, extending the total project timeline, or reduce the scope of the human anchor to a pre-computed proxy dataset.
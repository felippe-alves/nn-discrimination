# LLM Simulator — Adequacy Analysis

> Assessed on 2026-05-03 against the theoretical framework in `Discrimination2025(1).pdf`  
> ("Discrimination in a Society of Neural Networks", Caticha et al.).

---

## Scope of the comparison

The paper presents two parallel frameworks for studying collective discrimination:

1. **Neural-network / Julia simulator** — agents are single-layer perceptrons whose weights **ŵ** and pairwise distrust **μ** are updated by the EDNNA algorithm (Entropic Dynamics for Neural Networks). This produces a closed-form phase diagram in the `(f_d, d)` space.
2. **LLM simulator** — agents are LLM instances that update expressed opinions and trust in response to natural-language interactions. This is a *behavioral analogy test*, not a re-implementation of EDNNA.

The LLM simulator is specifically scoped to reproduce the **order-parameter phase structure** of Phases II–IV. It does not attempt to model the spin glass phase (I), the frustration measures, the EDNNA update equations, or the α = P/K agenda-complexity dependence.

---

## Overall rating: 6 / 10

Good structural alignment on the macroscopic experimental design; limited by three fundamental gaps that prevent quantitative comparison without corrections.

---

## What maps correctly

### 1. Phase diagram parameter space
The sweep over `(f_d, d)` — fraction of discriminating agents and discrimination field intensity — correctly covers the axes of the theoretical phase diagram (Fig. 1). `expand_points` in `manifest.py` parameterises the grid.

### 2. Order parameter formulas
`llm_sim/order_parameters.py` implements eqs. 27–29 exactly:

| Paper | Code field |
|---|---|
| $R_{w,\mu} = \frac{1}{N(N-1)}\sum_{J<I} \rho_{IJ}(\eta_{I\|J}+\eta_{J\|I})$ | `r_w_mu` |
| $R_{\mu,c} = \frac{1}{N(N-1)}\sum_{J<I} G_{IJ}(\eta_{I\|J}+\eta_{J\|I})$ | `r_mu_c` |
| $R_{c,w} = \frac{1}{N(N-1)}\sum_{J<I} G_{IJ}\rho_{IJ}$ | `r_c_w` |

The ideological overlap $\rho_{IJ}$ is the cosine similarity of Likert response vectors — a direct analog of $\cos\theta_{IJ} = \hat{\mathbf{w}}_I\cdot\hat{\mathbf{w}}_J/(|\hat{\mathbf{w}}_I||\hat{\mathbf{w}}_J|)$.

### 3. Trust variable remapping (fixed in this commit)
The paper's trust variable $\eta_{I|J} = 1 - 2\varepsilon(z_{J|I}) \in [-1, +1]$ (where $+1$ = fully trusted, $-1$ = fully distrusted). The LLM sim previously mapped Likert trust labels to $[0, 1]$, making the order parameters incomparable. The remapping

$$\eta_{I|J} = 2 \cdot \frac{k_{I|J} - 1}{L - 1} - 1$$

was applied in `order_parameters.py`, aligning the LLM order parameters with the theoretical convention. See also `docs/llm_sim_methods_note.md` for the full methods description.

### 4. Two-group structure and discrimination cases
Groups A/B, discriminator fraction `f_d`, and all six $D$-matrix cases from Table I of the paper are correctly implemented in `llm_sim/policy.py`. The current focus is Case 5 ($D_5$: symmetric out-group intolerance), which is correct per Table I.

---

## Critical gaps

### Gap 1 · Trust range mismatch → spin glass phase invisible (partially fixed)
The paper's $R_{\mu,c}$ ranges from $-1$ (distrust perfectly anti-correlated with class) to $+1$. Before the fix in this commit the LLM sim's trust values were bounded to $[0, 1]$, making the entire $d < 0$ (spin glass / Phase I) region undetectable. The remapping to $[-1, +1]$ corrects this.

**Remaining limitation:** Phase I is still out of scope for the LLM experiment — see next gap.

### Gap 2 · Discrimination mechanism is qualitatively different from the paper's field shift
The paper's discriminating agents apply an additive shift to the stability field: $h_w^D = h_w + D_{e|r}$ (eq. 25). This modulates the EDNNA modulation functions $F_w$ and $F_\mu$ and shifts the basins of attraction in $(h_w, h_\mu)$ space in a mathematically precise way (Fig. 4).

The LLM simulator implements discrimination as a natural-language prompt instruction: discriminating receptors are told to treat out-group emitters with a degree of skepticism proportional to $|d|$. These are qualitatively different mechanisms. The LLM experiment therefore tests: *"do LLM agents given discrimination instructions produce macroscopic patterns qualitatively consistent with the neural-network theory?"* — not: *"does EDNNA with field shift $D$ produce these patterns?"*

### Gap 3 · No EDNNA dynamics
The EDNNA update equations (eqs. 13–20) and their four modulation functions $F_w, F_C, F_\mu, F_V$ are the heart of the theoretical model. In particular the $(1 - 2\Phi)$ prefactor in eqs. 21 and 23 can drive negative learning (unlearning). The LLM sim has no equivalent; each step is an independent LLM call whose internal computation is opaque. Whether LLMs spontaneously exhibit the dissonance-avoidance structure of EDNNA is an open empirical question.

### Gap 4 · Frustration measures $B_I$ and $B_A$ not computed
The paper uses triple-product frustration (eq. 30) to distinguish Phase I (spin glass, frustrated) from Phases II–IV. The LLM sim computes only $R_{w,\mu}$, $R_{\mu,c}$, $R_{c,w}$. Without $B_I$ and $B_A$, the spin glass phase cannot be identified even in principle. This gap is acceptable given the stated scope (Phases II–IV only).

### Gap 5 · No control over $\alpha = P/K$ (agenda complexity)
Fig. 7 of the paper shows that whether affective or ideological polarization comes first depends critically on $\alpha = P/K$ (issues / embedding dimensionality). This drives a qualitative reversal in the phase structure. In the LLM sim, $P$ is fixed (60 questions) and $K$ is undefined (the LLM's internal space). The $\alpha$-dependence cannot be tested.

---

## Summary of what the LLM experiment can and cannot test

| Testable with LLM sim | Not testable |
|---|---|
| Trust-Class correlation ($R_{\mu,c}$) emerging when $f_d, d > 0$ | EDNNA-specific phase transition mechanism |
| Phases III vs IV separation (ideology-driven vs class-driven distrust) | Phase I (spin glass, $d < 0$) — out of scope |
| Qualitative consistency of the phase boundary location with the theory | Quantitative boundary location |
| Ideological coherence ($R_{c,w}$) emerging under discrimination | $\alpha = P/K$ dependence of phase ordering |
| Order parameter hierarchy across the $(f_d, d)$ grid | Frustration measures $B_I$, $B_A$ |

---

## Interpretation of a positive result

If the LLM experiment reproduces the Phase II → III → IV progression as `(f_d, d)` grows, it suggests that the macroscopic discrimination phases are a robust emergent property of the interaction structure and discrimination field, rather than being specific to the EDNNA learning algorithm. This would strengthen the paper's claim that the phase diagram characterises a general class of discriminating agent societies.

Conversely, quantitative disagreement between the two simulators would indicate that the precise update rule matters for the location of the phase boundaries, even if the qualitative topology is preserved.

---

## Related documents

- `docs/llm_sim_methods_note.md` — draft Section V methods text for the paper, including the formal definition of the trust remapping and the order parameter measurement procedure.
- `docs/code_review.md` — full code review; several issues directly affected the correctness of the order parameters (C4, M1) and trust range (trust remapping fix).

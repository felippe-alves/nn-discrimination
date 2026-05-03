# LLM Simulator: Methods Note for Section V

## Scope of the LLM experiment

The LLM simulator is designed as a **behavioral analogy test**, not a re-implementation of the EDNNA learning algorithm. Its purpose is narrow and specific: to check whether a society of LLM agents — placed in the same two-group structure and instructed to behave with varying degrees of inter-group tolerance — produces macroscopic collective states that are qualitatively consistent with the order-parameter phase diagram (Phases II–IV) derived from the neural network model.

The simulator does not model, and does not claim to test, the following aspects of the theory:

- The EDNNA update equations (eqs. 13–20) and their modulation functions $F_w, F_C, F_\mu, F_V$.
- The spin glass phase (Region I, $d < 0$), which requires negative Trust-Class correlation.
- The frustration measures $B_I$ and $B_A$ (eq. 30) that distinguish balanced from unbalanced triple configurations.
- The dependence of affective-ideological ordering on agenda complexity $\alpha = P/K$.

## Agent setup

A society of $N$ agents is partitioned into two classes $A$ and $B$ of equal size. A fraction $f_d$ of agents in each class are designated discriminating agents. At each interaction step, a receptor agent and an emitter agent are selected at random; the receptor reads the emitter's expressed opinion on a randomly chosen issue and updates both its own opinion and its stated trust of the emitter.

The discrimination field $d$ is introduced not as an additive shift to the stability field (eq. 25) but as a prompt-level instruction: discriminating receptors are told to treat out-group emitters with a degree of skepticism proportional to $|d|$, and in-group emitters with a corresponding degree of charitable interpretation. Non-discriminating agents receive no such instruction and update their opinion and trust freely. This operationalizes the same asymmetry captured by the $D_{e|r}$ matrix in the neural network model, while remaining compatible with how LLMs process information.

## Measuring the order parameters

At the end of each run, agent ideology is elicited through a fixed 60-item questionnaire. Each agent's responses are encoded as an ordinal vector $\mathbf{v}_I \in \{1,\dots,L\}^P$, where $L$ is the Likert scale width and $P = 60$ is the number of questions. The ideological overlap between agents $I$ and $J$ is

$$\rho_{IJ} = \frac{\mathbf{v}_I \cdot \mathbf{v}_J}{\|\mathbf{v}_I\|\,\|\mathbf{v}_J\|},$$

which is the LLM analog of $\cos\theta_{IJ} = \hat{\mathbf{w}}_I \cdot \hat{\mathbf{w}}_J / (|\hat{\mathbf{w}}_I||\hat{\mathbf{w}}_J|)$ from the theory.

Agent trust is elicited through a separate all-pairs questionnaire. Each agent reports a trust label for every other agent on the same Likert scale. To align with the theory's convention $\eta_{I|J} = 1 - 2\varepsilon(z_{J|I}) \in [-1, +1]$ — where $+1$ denotes full trust and $-1$ full distrust — the ordinal trust label of agent $I$ toward agent $J$ is mapped as

$$\eta_{I|J} = 2\,\frac{k_{I|J} - 1}{L - 1} - 1,$$

where $k_{I|J} \in \{1,\dots,L\}$ is the reported trust rank. This places complete trust at $+1$, complete distrust at $-1$, and the neutral mid-point at $0$, matching the theoretical definition exactly.

The three order parameters are then computed from eqs. 27–29:

$$R_{w,\mu} = \frac{1}{N(N-1)} \sum_{J<I} \rho_{IJ}(\eta_{I|J} + \eta_{J|I}),$$

$$R_{\mu,c} = \frac{1}{N(N-1)} \sum_{J<I} G_{IJ}(\eta_{I|J} + \eta_{J|I}),$$

$$R_{c,w} = \frac{1}{N(N-1)} \sum_{J<I} G_{IJ}\,\rho_{IJ},$$

where $G_{IJ} = 1$ if $I$ and $J$ belong to the same class and $0$ otherwise.

## What the comparison tests

The experiment sweeps a grid of $(f_d, d)$ values and measures the three order parameters at each point. A qualitative match with the neural network phase diagram would be evidenced by:

- **Phase II (neutral):** All three correlations near zero for small $f_d$ and small $|d|$.
- **Phase III (discriminatory with ideology):** High $R_{\mu,c}$ accompanied by high $R_{c,w}$ and $R_{w,\mu}$ for intermediate $f_d$ and $d$.
- **Phase IV (pure discriminatory):** High $R_{\mu,c}$ with low $R_{c,w}$ and low $R_{w,\mu}$ for large $d$, where class alone — independent of shared opinions — drives distrust.

The appearance of these regions in LLM output would suggest that the macroscopic discrimination phases are a robust emergent property of the interaction structure and the discrimination field, rather than being specific to the EDNNA learning algorithm. Conversely, quantitative disagreement between the two simulators would indicate that the precise update rule matters for the location of the phase boundaries, even if the qualitative topology is preserved.

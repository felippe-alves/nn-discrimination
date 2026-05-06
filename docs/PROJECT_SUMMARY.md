# Project Summary: LLM Discrimination Model Simulation

This project simulates the emergence of collective discrimination and polarization using Large Language Models (LLMs) as interacting agents. The architecture is a dual-engine hybrid: it validates experimental LLM behaviors against a foundational statistical-mechanics mathematical theory implemented in Julia.

## 1. Directory Tree & File Overview

The codebase is organized into several key directories:
*   `bin/` - Execution entry points (`llm_runner.py`, `runner.jl`, etc.).
*   `data/` - Static configurations such as `ideology_questionnaire*.json`, persona descriptions, and issues.
*   `docs/` - Documentation, methods notes, and code review records.
*   `llm_sim/` - Core Python engine for the LLM simulation.
*   `llm-plan-execution/` and `llm-text-plan-execution/` - Implementation tracking markdown files.
*   `manifests/` - TOML files defining specific experiment configurations (sweeps over f_d and d).
*   `notebooks/` - Analysis notebooks (Jupyter/Marimo) and plotting code for generating phase diagrams.
*   `output/` - SQLite databases from runs, PNG figures, and JSON comparisons.
*   `scripts/` - Higher-level evaluation scripts (e.g., `compare_llm_phase_diagram.py`).
*   `src/` - Julia implementation of the foundational theoretical model (`NeuralDiscrimination.jl`).
*   `test/` - Unit tests for Python and Julia code.
*   `Discrimination2025.md` - Converted Markdown representation of the theoretical paper `Discrimination2025(1).pdf`.

## 2. Code Summaries

### Python Simulation (`llm_sim/`)
*   **`orchestrator.py` & `cli.py`**: Drive the experimental loop. The orchestrator executes experiments defined by `manifest.py`, dispatching interactions to LLM providers.
*   **`manifest.py`**: Defines `LLMSimManifest`, loading TOML parameters (fractions of discriminators, intensity of discrimination field, interaction steps, LLM temperature).
*   **`text_state.py` & `state.py`**: Manage the cognitive representations of agents. `TextAgentState` tracks personas, latent traits, issues narratives, and directed trust attitudes between agents.
*   **`interaction.py`, `prompts.py`**: Manages the construction of prompts sent to the LLM backend to simulate one-on-one information exchange. Prompts are used to elicit changes in an agent's opinion or trust based on the simulated interactions.
*   **`order_parameters.py`**: Analyzes the state of the agents to calculate the primary observables (r_w_mu, r_mu_c, r_cw) representing the correlation between opinions, trust, and group identity. 
*   **`issues.py` & `ideology_questionnaire.py`**: Handle loading textual issues and evaluating agents on Likert scales to convert text-based responses into numerical ideology matrices.

### Julia Mathematical Baseline (`src/`)
*   **`model.jl`**: Implements the `Model` and `Agent` structs mapping directly to the neural-network statistical mechanics derivation. Simulates Entropic Dynamics learning algorithms via equations like `modulation_f`.
*   **`metrics.jl` & `llm_metrics.jl`**: Computes the exact mathematical expected order parameters given an ideological similarity matrix (rho) and trust matrix (eta).

### Evaluation Scripts (`scripts/` & `notebooks/`)
*   **`compare_llm_phase_diagram.py`**: Compares the macroscopic observables extracted from the LLM databases against the Julia vector simulation baseline. It uses "statistical gates" (e.g. `_falsification_gates`, `_negative_control_gate`) to ascertain if the LLMs follow the predicted phase transitions.
*   **`notebooks/phase_diagram_overlay_marimo.py`**: Generates visual representations of the phase diagrams overlaying theoretical boundaries with the LLM data points.

## 3. Data and Result Files

*   **`data/*.json`**: Contains static inputs for the LLM agents. e.g. `ideology_questionnaire_realistic_v2_60.json` (questions used to extract opinions), `llm_persona_cards_v1.json` (agent personality seeding).
*   **`manifests/*.toml`**: Defines parameter sweeps (e.g. `llm_text_sample_points_50a_9likert.toml`).
*   **`output/*.sqlite`**: Primary databases storing raw interaction logs, agent states over time, and computed metrics.
*   **`output/*.png` / `output/*.json`**: Rendered outputs including overlaid phase diagrams (`estimated_runtime_heatmap_latency_comparison.png`), and the quantitative evaluation from `compare_llm_phase_diagram.py`.

## 4. Theoretical Paper Summary: "Discrimination in a society of Neural Networks"

The paper by Caticha et al. models the emergence of social polarization and discrimination by treating interacting agents as information processors (neural networks). 

**Theoretical Model**: Agents receive input (issues) and update both their ideological weights (opinions) and their trust (affect) toward other agents. This updating is governed by an Entropic Dynamics algorithm mimicking Bayesian learning. 

**Control Parameters**:
1.  **f_d**: The fraction of discriminatory agents in the society.
2.  **d**: The discrimination field (bias towards in-group vs. out-group).

**Order Parameters (Observables)**:
1.  **Trust-Class (r_mu_c)**: Correlation between group identity and interpersonal trust.
2.  **Opinion-Class (r_cw)**: Correlation between group identity and opinions.
3.  **Opinion-Trust (r_w_mu)**: Correlation between interpersonal trust and shared opinions.
*Frustration* (structural imbalance in triads) is also analyzed based on agenda complexity.

**Predictions**:
The system exhibits multiple phases:
*   **(I) Spin Glass**: Tolerance to out-groups.
*   **(II) Neutral**: Typical polarization unrelated to class (f_d or d is small).
*   **(III) Discriminatory Phase 1**: High Opinion-Class and Trust-Class correlation.
*   **(IV) Discriminatory Phase 2**: Distrust is correlated to class, irrespective of actual opinions.

## 5. Mapping Simulation to Theory

*   **(a) What the simulation is testing**: It tests whether the macroscopic phase boundaries predicted by the neural network math model naturally emerge in societies of interacting LLM agents instructed to embody different personas and tolerance levels.
*   **(b) Theoretical quantities measured**: The three macroscopic correlations (r_w_mu, r_mu_c, r_cw) are calculated in `llm_sim/order_parameters.py`.
*   **(c) Mapping clarity**: The mapping is explicit but bridging the gap between math and language requires an intermediate step. LLMs engage in text dialogue; `ideology_questionnaire.py` and `likert.py` extract discrete numeric opinions (equivalent to neural network weights) from their text output, while direct prompts measure their evolving trust levels (equivalent to the mu parameter). These numeric extracts are fed to `metrics.jl` for order parameter extraction matching the theory.

## 6. Flags & Potential Issues

*   **Sample Size Constraints**: The manifest `llm_text_sample_points_10a_10steps` implies some experiments might be running with very small populations (N=10) due to the cost/latency of LLM calls, whereas the thermodynamic limit of the paper assumes large N. This could lead to high variance.
*   **Prompt Sensitivity**: `compare_llm_phase_diagram.py` has a `_projection_sensitivity_gate`. The mapping from abstract mathematical fields (d) to specific natural language instructions in the prompts is delicate and potentially fragile.
*   **Missing Statistical Rigor**: While statistical gating is implemented in the Python comparison script, ensuring these gates correctly handle the high variance expected from small N LLM simulations versus the exact equations is a point of risk.
*   **Unclear Agenda Complexity**: The paper notes that agenda size (P) affects whether ideology drives trust or vice versa. It is unclear if the `llm_sim` manifests sweep this variable adequately to verify that dynamic.
*   **Documentation**: Although documentation exists, there is no high-level user guide beyond a brief README. The `Makefile` suggests complex build processes but does not specify environment prerequisites explicitly for a new user without examining `Project.toml` and `pyproject.toml`.
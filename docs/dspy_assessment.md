# DSPy Assessment for LLM Social Simulation

## What DSPy Is

DSPy is a declarative framework for building modular LLM pipelines. Instead of writing prompt strings manually, you define *what* a module should do via a **Signature** (input/output specification) and let an **Optimizer** figure out how the prompt should say it. The optimizer searches over a space of instruction variants and few-shot demonstrations, guided by a user-defined metric, and compiles the best-performing combination into the final prompt.

Core components:
- **Signatures**: input/output contracts with natural-language descriptions
- **Modules**: composable building blocks (`Predict`, `ChainOfThought`, `ReAct`, etc.)
- **Optimizers**: 14+ algorithms (`MIPROv2`, `BootstrapFewShot`, `BootstrapFinetune`, `COPRO`, `SIMBA`) that tune prompts and/or model weights against a metric

## Where DSPy Would Genuinely Help This Project

### 1. Few-shot demonstration synthesis

The most relevant application is augmenting what we already did with TextGrad. TextGrad rewrites the *instruction text* of the receptor turn prompt based on a textual critique of failures. DSPy's `BootstrapFewShot` and `MIPROv2` go further: they simultaneously optimize instructions *and* synthesize few-shot examples of correct behavior.

For our problem, few-shot examples may be more effective than any instruction text we can write. A prompt that includes 5–10 worked examples of the form:

> *Agent with distrust toward out-group emitter, d_txt=7, emitter advocates support → agent moves stance away from support*

would anchor the repulsion behavior more concretely than any imperative sentence. This is something TextGrad does not do and we have not tried.

### 2. Systematic search over prompt variants

TextGrad performs one gradient step at a time and is essentially a local search. DSPy optimizers like `MIPROv2` perform a more global search with budget allocation — they propose multiple candidate instructions, evaluate them against the metric, and select the best. If our current TextGrad-optimized instruction still fails to reproduce the phase transition after the Ollama probe results come in, DSPy would let us search a wider space without manual iteration.

### 3. Model portability

DSPy decouples the program from the specific model. An optimized DSPy module compiled for GPT-4.1-mini can be recompiled for `qwen2.5:14b` via Ollama with a single call, because the optimizer re-runs the search against the new model rather than porting prompt strings. Given that we are currently switching between cloud providers (OpenRouter) and local inference (Ollama), this would reduce the manual re-tuning work when the model changes.

## Where DSPy Is Less Relevant

DSPy is designed around *pipelines* — chains of LLM calls where you optimize the full input-to-output chain end-to-end. Our simulation is not a pipeline; it is a dynamical system where the signal of interest (gap amplification, order parameters) is an emergent population-level phenomenon, not the answer to a single structured query.

Mapping gap amplification back into a DSPy metric that can guide per-call prompt optimization is non-trivial. The population-level metric is too indirect and too slow (~60–90 min per probe) to serve as the optimization target. This is why the single-agent test battery approximation (12 contrastive scenarios, ~5 min) was the right reduction for TextGrad — and the same reduction would be needed for DSPy.

## Comparison to TextGrad

| Dimension | TextGrad | DSPy |
|---|---|---|
| Optimization target | Instruction text only | Instruction + few-shot examples |
| Search strategy | Local (one gradient step at a time) | Global (multi-candidate, budget allocation) |
| Evaluation unit | Single LLM call with textual loss | User-defined metric over dataset |
| Few-shot synthesis | No | Yes (`BootstrapFewShot`, `MIPROv2`) |
| Model portability | Manual re-run | Recompile against new model |
| Setup cost | Low (wraps existing provider) | Medium (requires DSPy Signature + dataset) |
| Convergence speed | Fast when problem is local (2 steps in our case) | Slower but broader coverage |

TextGrad is the right tool when you have a clear failure mode and want a fast, interpretable fix. DSPy is the right tool when you want to search more broadly, need few-shot demonstrations, or want to reuse the same optimization pipeline across multiple models.

## Empirical Results (2026-05-06)

Both DSPy optimizers were run against the 12-scenario contrastive test battery using `qwen2.5:14b` via Ollama. The TextGrad-optimized zero-shot instruction was used as the baseline.

| Method | Score | Notes |
|---|---|---|
| TextGrad zero-shot (baseline) | **88.9%** | 8/9 on devset; 1 failure is a JSON field typo |
| `BootstrapFewShot` (4 demos) | 66.7% | Demos biased toward repel, hurt attract scenarios |
| `MIPROv2` auto="light" (0 demos) | 77.8% | Instruction-only search; still below baseline |

**Finding**: DSPy optimization does not improve over the existing TextGrad prompt for `qwen2.5:14b`. The model already handles attract/repel correctly zero-shot. Adding few-shot examples consistently hurts. MIPROv2 instruction search also underperforms.

The single baseline failure is a JSON field name typo (`updated_ststance_label` instead of `updated_stance_label`) that qwen2.5:14b produces on one specific scenario (attract, d_txt=10, high initial trust). This is a model quirk in DSPy's JSONAdapter format; it does not affect the actual simulation, which uses a different prompt format in `_render_receptor_turn_prompt()`.

## Recommendation

**DSPy is not the path forward for this model.** The TextGrad-optimized instruction (88.9% on the contrastive battery) is already near-optimal for qwen2.5:14b. Further improvement should come from:
1. Running a full population-level probe to see if gap amplification > 1.0 is achievable with the current prompt.
2. If not, switching to a model with stronger instruction-following (e.g., a larger Ollama model or cloud provider) rather than prompt engineering.

The `scripts/dspy_receptor_optimizer.py` script remains available for re-evaluation if the model changes.

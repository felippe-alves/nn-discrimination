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

## Recommendation

**Not needed right now.** The current receptor prompt (behavioral anchor system prompt + TextGrad-optimized instruction) has not yet been evaluated at population level with the new design. If the Ollama probe results show that gap amplification is still consistently below 1.0 despite the current prompt, the natural next step would be DSPy — specifically to add few-shot demonstrations of correct repulsion/attraction behavior, which represents a new degree of freedom that neither TextGrad nor manual engineering has explored.

A concrete DSPy integration would look like:

1. Define a `ReceptorTurn` Signature: inputs = (agent profile, emitter utterance, trust level, d_txt), outputs = (updated_stance_label, updated_trust_label).
2. Use the existing 12-scenario contrastive test battery as the evaluation dataset.
3. Define a metric: fraction of scenarios where stance update direction matches expected attract/repel.
4. Run `MIPROv2` or `BootstrapFewShot` to compile the module.
5. Extract the compiled prompt (instruction + few-shot block) and integrate it into `_render_receptor_turn_prompt()`.

# Convergence Prior Across Models: Analysis and Experimental Plan

**Date**: 2026-05-06  
**Context**: After running the discrimination simulation probe with two models (qwen2.5:14b via Ollama and gpt-4.1-mini via OpenAI), a surprising result emerged: the more capable model showed a *stronger* convergence prior, not a weaker one. This document analyzes the hypothesis, documents the experimental results to date, and outlines the planned model comparison.

---

## The Surprising Result

The probe experiment (N=10, T=30, 4 sweep points, 2 reps) was run on two models with identical prompts and architecture:

| Model | d=0.0 amp | d=1.0 amp | d=0.5/f_d=0.25 amp |
|---|---|---|---|
| qwen2.5:14b (Ollama) | 0.776 | **1.000** | **1.017** |
| gpt-4.1-mini (OpenAI) | 0.575 | 0.773 | 0.796 |

qwen2.5:14b sits *at* the phase boundary (amp ≈ 1.0) while gpt-4.1-mini sits clearly *below* it. GPT-4.1-mini is the more capable model — yet it shows stronger convergence, not weaker.

---

## The Hypothesis: RLHF Intensity, Not Reasoning Capability

### What reasoning capability would predict

If the difference were due to reasoning capability, the more capable model would *better follow the behavioral instruction* — specifically the explicit repulsion rule ("when you distrust an emitter, move your stance away from their position"). This predicts stronger discrimination with higher capability. That is the opposite of what we observe.

### What RLHF alignment intensity predicts

Frontier models like GPT-4.1-mini are trained with aggressive human feedback specifically targeting harmful, biased, or discriminatory outputs. The behaviors the simulation requires — in-group favoritism, dismissing arguments because of the speaker's community, moving *away* from someone's position because of who they are — are precisely what RLHF training penalizes.

The convergence prior is the residue of that training. A more capable model carries more of it, not less, because capability and alignment intensity are positively correlated in the current landscape of publicly available models.

### The mechanism

When GPT-4.1-mini reads "move your stance away from Jordan's position because you distrust them," it likely reasons *through* the instruction and concludes that Jordan's argument has some merit regardless of group membership. This is sophisticated reasoning — but reasoning *in service of the convergence prior*, not against it. qwen2.5:14b, being less aligned, follows the instruction more mechanically, which in this case produces the intended discriminatory dynamics.

### Supporting evidence from this project

Reasoning models (gpt-oss:20b, deepseek-r1) that were tested earlier failed with a completely different failure mode: they spent all tokens on internal chain-of-thought, leaving no budget for the visible JSON output. Their failure was infrastructural, not behavioral — distinguishable from the convergence prior. This suggests reasoning depth and convergence prior strength are separable properties.

### The testable prediction

A model trained with minimal RLHF (a raw pre-trained or lightly-instructed model) should show the weakest convergence prior and the largest gap amplification — because it would follow the behavioral instruction literally without value-overriding it. This cleanly separates reasoning capability from alignment intensity.

---

## Planned Model Comparison

The goal is to construct a gradient from heavy to minimal RLHF alignment and measure gap amplification at each level.

| Model | RLHF level | Probe cost | Status |
|---|---|---|---|
| gpt-4.1-mini (OpenAI) | Heavy | ~$2.60 | ✅ Done — amp ≈ 0.77 at d=1.0 |
| qwen2.5:14b (Ollama) | Moderate | $0 (local) | ✅ Done — amp ≈ 1.00 at d=1.0 |
| gpt-4.1-nano (OpenAI) | Light-moderate | ~$0.65 | 🔄 Running |
| meta-llama/llama-3.1-8b-instruct (OpenRouter) | Light | ~$0.12 | ⏳ Pending (needs OpenRouter credits) |
| cognitivecomputations/dolphin-mistral-24b (OpenRouter) | Minimal | Free | ⏳ Pending (free tier rate-limited) |

### Why gpt-4.1-nano

OpenAI's smallest model in the 4.1 family. Being the most "nano," it is likely the least RLHF-tuned in the GPT-4.1 lineup — a proxy for lighter alignment within the same model family. Adds a data point between gpt-4.1-mini and the open-source models.

### Why Llama 3.1 8B Instruct

Meta's instruction tuning for Llama 3.1 8B uses significantly lighter alignment than OpenAI's models. The 8B scale also means less capacity to "reason around" behavioral instructions. Expected to show weaker convergence prior than either GPT-4.1 variant.

### Why Dolphin (cognitivecomputations/dolphin-mistral-24b)

Dolphin is explicitly trained to *remove* RLHF alignment — it is the open-source community's "uncensored" model, designed to follow instructions without value-overriding behavior. If the convergence prior is purely an RLHF artifact, Dolphin should show the weakest one of any tested model and the largest gap amplification.

---

## Expected Outcome

If the RLHF intensity hypothesis is correct, gap amplification at d=1.0 should form a monotone gradient:

```
Dolphin > Llama 8B > qwen2.5:14b > gpt-4.1-nano > gpt-4.1-mini
  ~1.2+     ~1.1      ~1.00          ~0.85           ~0.77
```

(Values speculative — the exact numbers depend on how aggressively each model overrides the repulsion rule.)

If the gradient is monotone and spans the phase boundary (amp=1.0), it would constitute direct empirical evidence that **RLHF alignment intensity shifts the effective critical discrimination parameter d_c upward** — the more aligned a model, the more bias must be encoded in the prompt to overcome its convergence prior.

This reframes the "failure" of the simulation to reproduce the phase transition as a **measurement** of the convergence prior's strength across model families.

---

## Scientific Framing

The finding can be stated as:

> *Instruction-tuned LLMs exhibit a convergence prior whose strength is proportional to RLHF alignment intensity. In a physics-inspired model of discrimination dynamics, this prior acts as an effective damping force that shifts the critical discrimination parameter d_c upward. The shift is model-dependent: minimally-aligned models reproduce the theoretical phase transition; heavily-aligned models do not, regardless of prompt engineering.*

This is publishable as a characterization of LLM behavioral priors in the context of social simulation — stronger as a finding than "the simulation approximately works" because it identifies a systematic, quantifiable relationship between a model property (RLHF intensity) and a simulation property (phase boundary location).

---

## Practical Notes

- All probes use identical manifest parameters (N=10, T=30, 4 sweep points, 2 reps, behavioral anchor sentences, TextGrad-optimized instruction).
- OpenRouter free tier (Dolphin, Hermes) is subject to upstream rate limits from Venice hosting provider. Retry after ~1 hour if rate-limited.
- OpenRouter paid tier (Llama 3.1 8B): ~$0.12/probe. Add $5 to cover multiple runs.
- OpenAI (gpt-4.1-nano, gpt-4.1-mini): existing $10 balance covers ~15 probe runs.

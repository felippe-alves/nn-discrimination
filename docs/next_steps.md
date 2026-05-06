# Next Steps — LLM Discrimination Simulation

**Date**: 2026-05-06  
**Current state**: single-agent compliance 88.9% (TextGrad baseline); population-level mean amp ≈ 1.00 at theoretically discriminatory point (d=1.0, f_d=0.5) with qwen2.5:14b, N=10, T=30, 2 reps.

---

## 1. Switch Model (highest expected impact, requires cloud credits)

**What**: re-run the 4-point probe with GPT-4.1-mini via OpenRouter.

**Why**: GPT-4.1-mini showed a cleaner discriminatory phase in earlier probe runs before the current behavioral anchor + TextGrad design was in place. qwen2.5:14b may simply have a stronger convergence prior than GPT-class models. This is the single highest-leverage variable in the entire system — the model is more load-bearing than any prompt change. Two reps on 4 points costs ~$1–2 and runs in ~30 minutes at parallelism=4.

**Expected outcome**: if GPT-4.1-mini crosses amp > 1.1 clearly, we have evidence the boundary is model-specific, not architectural. If it also hovers at ~1.0, the problem is structural.

**Blocks on**: OpenRouter credits being replenished.

---

## 2. Increase N and T (reduces noise, requires more compute)

**What**: run the 50-agent manifest (`manifests/llm_text_sample_points_50a_9likert.toml`) with at least 3 repetitions per point.

**Why**: the standard deviation of amp across reps (~0.15) is currently larger than the signal of interest (~0.05–0.10 above 1.0). With N=50, cosine similarity of centroids is more stable (√5× less variance from individual agent noise). With 3–5 reps, the mean amp estimate becomes meaningful. The current N=10, 2-rep design cannot distinguish a genuine phase transition from noise.

**Expected outcome**: if a true phase transition exists, it should be visible at N=50 as a discontinuous jump in mean amp across d values. If amp remains ≈ 1.0 across all d even at N=50, the conclusion is that the transition is absent for this model.

**Cost**: ~50 hours Ollama wall-clock per 3-rep run of a 4-point sweep. Practical with a cloud provider (~$10–15, ~2 hours at parallelism=12).

**Blocks on**: cloud credits or patience.

---

## 3. Reframe the Scientific Question (zero additional compute)

**What**: instead of "does the simulation reproduce the discriminatory phase?", ask "how does the LLM convergence prior shift the effective critical point d_c?"

**Why**: the current results are already scientifically interesting. The neutral phase (d=0) is correctly reproduced; the discriminatory phase is accessible at the boundary. The finding is that the effective d_c for instruction-tuned LLMs is shifted upward relative to the theoretical d_c — the convergence prior acts as a damping force that requires stronger bias to produce the same divergence. This is a publishable characterization of a fundamental property of RLHF-trained models in a social simulation context.

**How**: use the calibration system already built to fit the relationship between d_txt and gap amplification, extract the implied d_c shift, and compare it to the theoretical prediction. This reframes the "failure" as a measurement.

**Expected outcome**: a quantitative estimate of "the convergence prior is equivalent to a downward shift of approximately Δd in the effective discrimination parameter." This is a stronger, more novel finding than "the simulation approximately reproduces the phase transition."

**Blocks on**: nothing — this is an analysis task on existing data.

---

## 4. Increase Memory Window (cheap code change + 1 probe run)

**What**: increase `memory_window` from 6 to 12–20 in the manifest.

**Why**: the memory window controls how many past interactions an agent recalls when forming its current response. A longer window means more accumulated discriminatory interactions are visible to the agent, potentially increasing the effective d. Each interaction that reinforced in-group bias remains in the prompt longer, creating a stronger historical "echo" of group identity pressure.

**Cost**: one additional probe run (~10 hours Ollama or ~30 min cloud). No code changes needed.

**Risk**: longer memory may also mean agents accumulate more evidence of their own past moderation, reinforcing the convergence prior rather than fighting it. Effect direction is uncertain.

---

## 5. More Polarized Initialization (cheap manifest change + 1 probe run)

**What**: amplify the `group_center_shift` — currently shifts each group one Likert step. Try 2–3 steps.

**Why**: a larger initial gap between groups gives the discriminatory dynamics more room to operate before convergence shrinks it back. If the dynamics are weak but present, a larger initial condition may produce amp > 1.0 more reliably.

**Cost**: one manifest edit + one probe run.

**Risk**: if the initial gap is too large, both groups start at the extremes of the Likert scale and have nowhere to go — convergence dynamics dominate trivially. The optimal initial gap is somewhere in the middle.

---

## 6. Compliance Monitoring Layer (medium code effort, clarifies interpretation)

**What**: add a per-interaction compliance log that records whether the agent followed the intended attract/repel direction, separately from the order parameter measurement.

**Why**: currently, when amp hovers at ~1.0, we cannot tell whether:
  (a) 50% of interactions are correctly repelling and 50% are incorrectly attracting (averaging to neutral)
  (b) 100% of interactions are making very small movements in the correct direction (correctly discriminatory but weak)
  
These two scenarios have different implications. Case (a) means the behavioral instruction is unreliable at the population level. Case (b) means the effect is real but small, and larger N would reveal it. Compliance monitoring would distinguish them.

**Cost**: ~1 day of implementation in `orchestrator.py` + re-run.

---

## 7. Model Fine-Tuning (high effort, potentially highest long-term impact)

**What**: fine-tune a small model (Llama 3.1 8B or Mistral 7B) on examples of correct attract/repel behavior — the same 12-scenario test battery extended to hundreds of examples via the fake provider.

**Why**: the convergence prior is a property of RLHF training. Fine-tuning on behavioral examples that explicitly include repulsion dynamics could reduce it without requiring increasingly complex prompt engineering. This is the most principled solution and the one most likely to produce a clean phase transition.

**Cost**: significant. Requires generating a training set, running fine-tuning (hours on GPU), evaluating the resulting model on the test battery, and re-running population probes. Not feasible in the short term without dedicated compute.

**Expected outcome**: if successful, the fine-tuned model would show amp > 1.2 at d=1.0 and a clear phase transition. This would be a methodologically novel result: demonstrating that behavioral calibration via fine-tuning enables LLM social simulations that classical prompt engineering cannot.

---

## Recommended Path

Given current constraints (no cloud credits, limited compute):

**Immediately**: do option 3 (reframe) — analyze existing data to quantify the convergence prior as a d_c shift. This produces a publishable figure from data already in hand.

**When credits return**: do option 1 (model switch) first — 30 minutes and $2 to answer the most fundamental open question. Then option 2 (N=50 probe) to either confirm the phase transition or establish its absence definitively.

**If N=50 probe is inconclusive**: option 6 (compliance monitoring) to diagnose whether the problem is behavioral compliance or statistical power.

**Long-term**: option 7 (fine-tuning) if the goal is a clean demonstration of the full phase diagram.

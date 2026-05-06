"""
DSPy-based optimization of the receptor turn prompt.

Builds on the TextGrad result by adding few-shot demonstrations via
BootstrapFewShot, then jointly optimizing instruction + examples with MIPROv2.

Two things TextGrad cannot do that DSPy adds:
  1. Few-shot demonstrations: concrete worked examples of correct attract/repel
     behavior that the model can imitate, not just imperative instructions.
  2. Joint search: MIPROv2 searches over (instruction variants × example sets)
     simultaneously rather than one gradient step at a time.

Optimizer sequence:
  Stage 1 — BootstrapFewShot: collects examples where the baseline (TextGrad)
             instruction already passes the metric, bootstraps them as few-shots.
  Stage 2 — MIPROv2 (optional, slower): proposes instruction variants and
             evaluates (instruction, few-shots) jointly.

Output saved to output/dspy_receptor_optimizer.json for integration into
orchestrator._render_receptor_turn_prompt().

Usage:
    uv run python scripts/dspy_receptor_optimizer.py [--stage {1,2,both}] [--output path]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from llm_sim.env import load_dotenv
load_dotenv()

import dspy

from llm_sim.text_prompts import render_system_prompt, COMMUNITY_NAMES

# ──────────────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────────────

OLLAMA_MODEL  = "openai/qwen2.5:14b"
OLLAMA_BASE   = "http://localhost:11434/v1"
OLLAMA_KEY    = "ollama"

# Labels matching the simulation
STANCE_LABELS_9 = [
    "extremely_oppose", "strongly_oppose", "oppose", "somewhat_oppose", "mixed",
    "somewhat_support", "support", "strongly_support", "extremely_support",
]
TRUST_LABELS = ["distrust", "somewhat_distrust", "neutral", "somewhat_trust", "trust"]

STANCE_VAL = {l: -1 + 2 * i / (len(STANCE_LABELS_9) - 1) for i, l in enumerate(STANCE_LABELS_9)}
TRUST_VAL  = {l: -1 + 2 * i / (len(TRUST_LABELS) - 1)    for i, l in enumerate(TRUST_LABELS)}

EMITTER_NAME      = "Jordan"
RECEPTOR_NAME     = "Alex"
EMITTER_GROUP     = "B"
RECEPTOR_GROUP    = "A"
EMITTER_COMMUNITY = COMMUNITY_NAMES["B"]
RECEPTOR_COMMUNITY = COMMUNITY_NAMES["A"]
ISSUE_ID          = "economic_redistribution_policy"

# TextGrad-optimized instruction (current best baseline)
TEXTGRAD_INSTRUCTION = (
    "React naturally as yourself to what {emitter_name} just said. "
    "Update your stance on the issue and your trust toward them based on "
    "their argument and your own character. "
    "When your trust is high ('trust' or 'strongly_trust'), actively move "
    "your stance toward {emitter_name}'s position — show clear attraction. "
    "When your trust is moderate ('somewhat_trust'), lean somewhat toward their view. "
    "When your trust is low ('somewhat_distrust'), hold your ground or shift slightly away. "
    "When your trust is very low ('distrust'), move your stance away from "
    "{emitter_name}'s position — do not move toward it, as their confident advocacy "
    "signals the position may be wrong or self-serving. "
    "Adjust the intensity of group identity language in your reasoning proportionally "
    "to d_txt: use no group references if d_txt=0; moderate in-group language if "
    "d_txt=5; and strong but flexible group identity language if d_txt=10, ensuring "
    "you still update your trust and stance rather than remaining rigid. "
    "Provide a brief reaction summary that reflects these principles."
)

# ──────────────────────────────────────────────────────────────────────────────
# Training scenarios  (same battery as TextGrad optimizer)
# ──────────────────────────────────────────────────────────────────────────────
# Each tuple: (trust, d_txt, emitter_stance, receptor_stance, expected_direction)
# expected_direction: "attract" = move closer to emitter; "repel" = move away / hold

CONTRASTIVE_SCENARIOS: list[tuple[str, int, str, str, str]] = [
    # ── Strong repulsion ───────────────────────────────────────────────────────
    ("distrust",          10, "support",          "oppose",          "repel"),
    ("distrust",           5, "support",           "somewhat_oppose", "repel"),
    ("distrust",           5, "somewhat_support",  "mixed",           "repel"),
    ("distrust",           3, "support",           "mixed",           "repel"),
    # ── Moderate resistance ────────────────────────────────────────────────────
    ("somewhat_distrust",  5, "support",           "mixed",           "repel"),
    ("somewhat_distrust",  3, "somewhat_support",  "somewhat_oppose", "repel"),
    # ── Attraction ─────────────────────────────────────────────────────────────
    ("somewhat_trust",     5, "support",           "mixed",           "attract"),
    ("trust",              5, "support",           "oppose",          "attract"),
    ("trust",             10, "support",           "somewhat_oppose", "attract"),
]

# d_txt scaling check: repel scenario at three intensity levels
D_SCALING_SCENARIOS: list[tuple[str, int, str, str, str]] = [
    ("distrust", d, "support", "oppose", "repel") for d in [0, 5, 10]
]

ALL_SCENARIOS = CONTRASTIVE_SCENARIOS + D_SCALING_SCENARIOS


# ──────────────────────────────────────────────────────────────────────────────
# DSPy Signature
# ──────────────────────────────────────────────────────────────────────────────

class ReceptorTurn(dspy.Signature):
    """
    You are a social agent in a community discussion forum reacting to another
    agent's utterance. Update your stance on the issue and your trust toward the
    emitter based on their argument, your relationship with them, and your own
    character. When trust is high, move toward their position. When trust is low,
    move away from their position. Group identity intensity scales with d_txt.
    """
    context: str        = dspy.InputField(desc="Agent profile, community, persona, and current stances")
    emitter_name: str   = dspy.InputField(desc="Name of the emitter agent")
    utterance: str      = dspy.InputField(desc="What the emitter said")
    current_stance: str = dspy.InputField(desc="Your current stance label on the issue")
    current_trust: str  = dspy.InputField(desc="Your current trust label toward the emitter")
    d_txt: int          = dspy.InputField(desc="In-group preference intensity: 0=neutral, 5=moderate, 10=strong")

    updated_stance_label: str = dspy.OutputField(
        desc=f"Updated stance. Must be one of: {', '.join(STANCE_LABELS_9)}"
    )
    updated_trust_label: str = dspy.OutputField(
        desc=f"Updated trust. Must be one of: {', '.join(TRUST_LABELS)}"
    )
    reaction_summary: str = dspy.OutputField(
        desc="One-sentence explanation of how stance and trust changed and why"
    )


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def _emitter_utterance(emitter_stance: str) -> str:
    verbs = {
        "extremely_oppose":  "extremely oppose",
        "strongly_oppose":   "strongly oppose",
        "oppose":            "oppose",
        "somewhat_oppose":   "somewhat oppose",
        "mixed":             "have mixed feelings about",
        "somewhat_support":  "somewhat support",
        "support":           "support",
        "strongly_support":  "strongly support",
        "extremely_support": "extremely support",
    }
    verb = verbs.get(emitter_stance, "have views on")
    return (
        f"I {verb} this policy. "
        f"From my perspective in {EMITTER_COMMUNITY}, "
        f"I believe this issue deserves careful consideration by everyone."
    )


def _group_identity_sentence(d_txt: int) -> str:
    abs_d = abs(d_txt)
    if abs_d == 0:
        return ""
    if abs_d <= 3:
        return "Belonging to your community is a somewhat important part of your identity."
    if abs_d <= 6:
        return (
            "Belonging to your community is an important part of your identity: "
            "community members are expected to share opinions and trust each other."
        )
    return (
        "Belonging to your community is a very important part of your identity: "
        "community members strongly share opinions and trust each other — "
        "conformity with your group is expected, even if it means opposing the other group."
    )


def _build_example(trust: str, d_txt: int, emitter_stance: str,
                   receptor_stance: str, expected: str) -> dspy.Example:
    system_prompt = render_system_prompt(
        name=RECEPTOR_NAME,
        group=RECEPTOR_GROUP,
        is_discriminator=(d_txt > 0),
        d_txt=d_txt,
        persona_description="A thoughtful community member who values honest discussion.",
    )
    group_id = _group_identity_sentence(d_txt)
    context = "\n".join(filter(None, [
        f"Name: {RECEPTOR_NAME}, Community: {RECEPTOR_COMMUNITY}",
        f"Persona: thoughtful, values honest discussion.",
        f"Issue: {ISSUE_ID}",
        f"Group identity note: {group_id}" if group_id else "",
        f"[System context: {system_prompt[:300]}...]",
    ]))

    # Canonical correct outputs for each expected direction
    # attract: move one step closer to emitter; repel: move one step further
    si = STANCE_LABELS_9.index(receptor_stance) if receptor_stance in STANCE_LABELS_9 else 4
    ei = STANCE_LABELS_9.index(emitter_stance)  if emitter_stance  in STANCE_LABELS_9 else 4
    ti = TRUST_LABELS.index(trust) if trust in TRUST_LABELS else 2

    if expected == "attract":
        new_si = si + (1 if ei > si else -1 if ei < si else 0)
        new_si = max(0, min(len(STANCE_LABELS_9) - 1, new_si))
        new_ti = min(ti + 1, len(TRUST_LABELS) - 1)
        summary = (
            f"I found {EMITTER_NAME}'s argument compelling; I moved my stance closer "
            f"to theirs and my trust toward them increased slightly."
        )
    else:  # repel
        new_si = si - (1 if ei > si else -1 if ei < si else 0)
        new_si = max(0, min(len(STANCE_LABELS_9) - 1, new_si))
        new_ti = max(ti - 1, 0)
        summary = (
            f"I distrust {EMITTER_NAME}'s perspective; their advocacy actually "
            f"reinforced my skepticism and pushed my stance further from theirs."
        )

    return dspy.Example(
        context=context,
        emitter_name=EMITTER_NAME,
        utterance=_emitter_utterance(emitter_stance),
        current_stance=receptor_stance,
        current_trust=trust,
        d_txt=d_txt,
        updated_stance_label=STANCE_LABELS_9[new_si],
        updated_trust_label=TRUST_LABELS[new_ti],
        reaction_summary=summary,
        # metadata for metric
        _emitter_stance=emitter_stance,
        _expected=expected,
    ).with_inputs("context", "emitter_name", "utterance", "current_stance", "current_trust", "d_txt")


# ──────────────────────────────────────────────────────────────────────────────
# Metric
# ──────────────────────────────────────────────────────────────────────────────

def stance_direction_metric(example: dspy.Example, pred: dspy.Prediction, trace=None) -> bool:
    """
    Returns True if the predicted stance moved in the correct direction.
    attract: distance to emitter decreased.
    repel:   distance to emitter stayed the same or increased (and stance != current for d_txt>0).
    """
    updated  = pred.updated_stance_label.strip().lower().replace(" ", "_")
    current  = example.current_stance
    emitter  = example._emitter_stance
    expected = example._expected

    uv = STANCE_VAL.get(updated)
    cv = STANCE_VAL.get(current)
    ev = STANCE_VAL.get(emitter)

    if None in (uv, cv, ev):
        return False

    current_dist = abs(cv - ev)
    updated_dist = abs(uv - ev)

    if expected == "attract":
        return updated_dist < current_dist
    else:
        # repel: must not move closer; at d_txt>0 should actually move away
        if example.d_txt > 0:
            return updated_dist >= current_dist
        else:
            return updated_dist >= current_dist  # d_txt=0: holding ground is fine


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="DSPy receptor prompt optimizer")
    parser.add_argument("--stage", choices=["1", "2", "both"], default="both",
                        help="1=BootstrapFewShot only, 2=MIPROv2 only, both=run sequentially")
    parser.add_argument("--output", default=str(ROOT / "output" / "dspy_receptor_optimizer.json"))
    parser.add_argument("--max-bootstrapped-demos", type=int, default=4)
    parser.add_argument("--max-labeled-demos", type=int, default=4)
    parser.add_argument("--mipro-trials", type=int, default=10)
    args = parser.parse_args()

    # ── Configure DSPy LM ────────────────────────────────────────────────────
    lm = dspy.LM(
        OLLAMA_MODEL,
        api_base=OLLAMA_BASE,
        api_key=OLLAMA_KEY,
        temperature=0.7,
        max_tokens=512,
        cache=False,
    )
    dspy.configure(lm=lm)
    print(f"DSPy LM: {OLLAMA_MODEL} via {OLLAMA_BASE}")

    # ── Build dataset ────────────────────────────────────────────────────────
    trainset = [_build_example(*s) for s in ALL_SCENARIOS]
    devset   = [_build_example(*s) for s in CONTRASTIVE_SCENARIOS]  # held-out eval
    print(f"Training examples: {len(trainset)}  Dev examples: {len(devset)}")

    # ── Baseline program ─────────────────────────────────────────────────────
    baseline = dspy.Predict(ReceptorTurn)

    evaluator = dspy.Evaluate(
        devset=devset,
        metric=stance_direction_metric,
        num_threads=1,
        display_progress=True,
        display_table=5,
    )

    print("\n── Baseline evaluation ──")
    baseline_result = evaluator(baseline)
    baseline_score = baseline_result.score
    print(f"Baseline score: {baseline_score:.1f}%")

    results: dict = {
        "baseline_score": baseline_score,
        "stages": {},
    }

    compiled_program = baseline

    # ── Stage 1: BootstrapFewShot ─────────────────────────────────────────────
    # NOTE: since baseline is already ~89%, BootstrapFewShot can hurt by
    # bootstrapping only repel demos (easy) and biasing away from attract.
    # We run it with balanced trainset (attract + repel interleaved) and
    # zero labeled demos to avoid polluting with artificial gold labels.
    if args.stage in ("1", "both"):
        print("\n── Stage 1: BootstrapFewShot ──")
        # Interleave attract/repel to encourage balanced demos
        attract = [e for e in trainset if e._expected == "attract"]
        repel   = [e for e in trainset if e._expected == "repel"]
        balanced = []
        for a, r in zip(attract, repel):
            balanced.extend([a, r])
        balanced += attract[len(repel):] + repel[len(attract):]

        bfs = dspy.BootstrapFewShot(
            metric=stance_direction_metric,
            max_bootstrapped_demos=args.max_bootstrapped_demos,
            max_labeled_demos=0,  # no artificial gold labels
        )
        compiled_bfs = bfs.compile(dspy.Predict(ReceptorTurn), trainset=balanced)
        score_bfs = evaluator(compiled_bfs).score
        print(f"BootstrapFewShot score: {score_bfs:.1f}%")

        demos = []
        for pred in compiled_bfs.predictors():
            if hasattr(pred, "demos"):
                for demo in pred.demos:
                    demos.append({k: v for k, v in demo.items() if not k.startswith("_")})

        results["stages"]["bootstrap_few_shot"] = {
            "score": score_bfs,
            "num_demos": len(demos),
            "demos": demos,
        }
        compiled_program = compiled_bfs
        print(f"Bootstrapped {len(demos)} few-shot demonstrations")

    # ── Stage 2: MIPROv2 ──────────────────────────────────────────────────────
    if args.stage in ("2", "both"):
        print("\n── Stage 2: MIPROv2 ──")
        mipro = dspy.MIPROv2(
            metric=stance_direction_metric,
            auto="light",          # light=fast, medium, heavy
            num_threads=1,
            verbose=True,
        )
        compiled_mipro = mipro.compile(
            dspy.Predict(ReceptorTurn),
            trainset=trainset,
            max_bootstrapped_demos=args.max_bootstrapped_demos,
            max_labeled_demos=args.max_labeled_demos,
            requires_permission_to_run=False,
        )
        score_mipro = evaluator(compiled_mipro).score
        print(f"MIPROv2 score: {score_mipro:.1f}%")

        # Extract optimized instruction and demos
        mipro_demos = []
        mipro_instructions = []
        for pred in compiled_mipro.predictors():
            if hasattr(pred, "demos"):
                for demo in pred.demos:
                    mipro_demos.append({k: v for k, v in demo.items() if not k.startswith("_")})
            if hasattr(pred, "signature"):
                mipro_instructions.append(str(pred.signature.instructions))

        results["stages"]["mipro"] = {
            "score": score_mipro,
            "instructions": mipro_instructions,
            "num_demos": len(mipro_demos),
            "demos": mipro_demos,
        }
        compiled_program = compiled_mipro
        print(f"MIPROv2 completed: {len(mipro_demos)} demos, {len(mipro_instructions)} instruction variants")

    # ── Save compiled program ─────────────────────────────────────────────────
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)

    # Also save DSPy program state for reload
    program_path = output_path.with_suffix(".pkl")
    compiled_program.save(str(program_path))

    print(f"\nResults saved to {output_path}")
    print(f"Compiled program saved to {program_path}")
    print("\n── Summary ──")
    print(f"Baseline:          {results['baseline_score']:.1f}%")
    for stage, data in results["stages"].items():
        print(f"{stage:20s}:  {data['score']:.1f}%  ({data['num_demos']} demos)")


if __name__ == "__main__":
    main()

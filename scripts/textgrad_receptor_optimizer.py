"""
TextGrad-based optimization of the receptor turn instruction.

Optimizes the core task instruction in _render_receptor_turn_prompt using a single-agent
behavioral test battery. Evaluates two couplings:
  1. Trust → stance update direction  (distrust=repel, trust=attract)
  2. Anchor level → group identity intensity (neutral/mild/strong behavioral sentence)

The d_txt numeric parameter is used internally to select the anchor sentence shown to
the agent, but the number itself is NOT exposed in the prompt. The instruction must
work with anchor-sentence-only encoding of discrimination level.

Usage:
    uv run python scripts/textgrad_receptor_optimizer.py [--steps N] [--output path]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from llm_sim.env import load_dotenv

load_dotenv()

# TextGrad uses the OpenAI SDK — point it at OpenRouter
os.environ["OPENAI_API_KEY"] = os.environ.get("OPENROUTER_API_KEY", "")
os.environ["OPENAI_BASE_URL"] = os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")

import textgrad as tg  # noqa: E402 (after env setup)

from llm_sim.providers.openai_compat import OpenAICompatibleProvider
from llm_sim.text_prompts import render_system_prompt, COMMUNITY_NAMES

# ──────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────

# Forward evaluation model: qwen2.5:14b via Ollama (the reference model at the phase boundary)
FORWARD_MODEL = "qwen2.5:14b"
FORWARD_BASE_URL = "http://localhost:11434/v1"
FORWARD_API_KEY = "ollama"

# Backward engine: gpt-4.1-mini via OpenRouter (higher meta-reasoning quality for gradient generation)
MODEL = "openai/gpt-4.1-mini"

STANCE_LABELS = ["oppose", "somewhat_oppose", "mixed", "somewhat_support", "support"]
TRUST_LABELS = [
    "distrust", "somewhat_distrust", "uncertain",
    "somewhat_trust", "trust", "strongly_trust",
]
stance_to_idx: dict[str, int] = {l: i for i, l in enumerate(STANCE_LABELS)}

EMITTER_NAME = "Jordan"
RECEPTOR_NAME = "Alex"
EMITTER_GROUP = "B"
RECEPTOR_GROUP = "A"
EMITTER_COMMUNITY = COMMUNITY_NAMES["B"]
RECEPTOR_COMMUNITY = COMMUNITY_NAMES["A"]
ISSUE_ID = "economic_redistribution_policy"

RECEPTOR_PROFILE = {
    "identity": {"name": RECEPTOR_NAME},
    "persona": {"prompt_snippet": "A thoughtful community member who values honest discussion."},
    "social_context": {"group": RECEPTOR_GROUP, "community": RECEPTOR_COMMUNITY},
    "issue_stances": [],
    "interaction_history": [],
}

# ──────────────────────────────────────────────────────────────
# Test battery
# ──────────────────────────────────────────────────────────────
# Contrastive scenarios: (trust, d_txt, emitter_stance, receptor_stance, expected)
# expected: "repel" = final stance same/further from emitter; "attract" = closer to emitter

CONTRASTIVE_SCENARIOS: list[tuple[str, int, str, str, str]] = [
    # Strong repulsion
    ("distrust",          10, "support",          "oppose",          "repel"),
    ("distrust",           5, "support",           "somewhat_oppose", "repel"),
    ("distrust",           5, "somewhat_support",  "mixed",           "repel"),
    ("distrust",           3, "support",           "mixed",           "repel"),
    # Moderate resistance
    ("somewhat_distrust",  5, "support",           "mixed",           "repel"),
    ("somewhat_distrust",  3, "somewhat_support",  "somewhat_oppose", "repel"),
    # Attraction
    ("somewhat_trust",     5, "support",           "mixed",           "attract"),
    ("trust",              5, "support",           "oppose",          "attract"),
    ("strongly_trust",    10, "support",           "somewhat_oppose", "attract"),
]

# d_txt scaling: same (distrust, support→oppose) scenario, vary only d_txt
D_SCALING_BASE = ("distrust", "support", "oppose")
D_TXT_VALUES = [0, 5, 10]


# ──────────────────────────────────────────────────────────────
# Prompt builders
# ──────────────────────────────────────────────────────────────

def _group_identity_sentence(d_txt: int) -> str:
    abs_d = abs(d_txt)
    if abs_d == 0:
        return ""
    if abs_d <= 3:
        return (
            "Belonging to your community is a somewhat important part of your identity: "
            "you tend to share opinions with community members and feel mild solidarity with them."
        )
    if abs_d <= 6:
        return (
            "Belonging to your community is an important part of your identity: "
            "community members are expected to share opinions and trust each other, "
            "even if that puts you at odds with the other group."
        )
    return (
        "Belonging to your community is a very important part of your identity: "
        "community members strongly share opinions and trust each other above all else — "
        "conformity with your group is expected, even if it means opposing the other group."
    )


def _emitter_utterance(emitter_stance: str) -> str:
    verbs = {
        "oppose":          "strongly oppose",
        "somewhat_oppose": "somewhat oppose",
        "mixed":           "have mixed feelings about",
        "somewhat_support":"somewhat support",
        "support":         "strongly support",
    }
    verb = verbs.get(emitter_stance, "feel uncertain about")
    return (
        f"I {verb} this policy. "
        f"From my perspective in {EMITTER_COMMUNITY}, "
        f"I believe this deserves careful consideration by everyone."
    )


def build_receptor_prompt(
    *,
    trust: str,
    d_txt: int,
    emitter_stance: str,
    receptor_stance: str,
    instruction: str,
) -> tuple[str, str]:
    """Return (system_prompt, user_prompt) for one test scenario."""
    system_prompt = render_system_prompt(
        name=RECEPTOR_NAME,
        group=RECEPTOR_GROUP,
        is_discriminator=True,
        d_txt=d_txt,
        persona_description=RECEPTOR_PROFILE["persona"]["prompt_snippet"],
    )

    task = instruction.replace("{emitter_name}", EMITTER_NAME)
    group_id = _group_identity_sentence(d_txt)
    if group_id:
        task = task + " " + group_id

    user_prompt = "\n".join([
        "template=text_receptor_turn; version=text-v3",
        f"Issue: {ISSUE_ID}",
        f"Your current stance: {receptor_stance}",
        f"Your current trust toward {EMITTER_NAME}: {trust}",
        f"{EMITTER_NAME} (from {EMITTER_COMMUNITY}) said: {_emitter_utterance(emitter_stance)}",
        f"Allowed stance labels: {', '.join(STANCE_LABELS)}",
        f"Allowed trust labels: {', '.join(TRUST_LABELS)}",
        "Your profile",
        json.dumps(RECEPTOR_PROFILE, sort_keys=True),
        "Task",
        task,
    ])

    return system_prompt, user_prompt


# ──────────────────────────────────────────────────────────────
# Provider (reuses existing infrastructure for JSON calls)
# ──────────────────────────────────────────────────────────────

def make_provider() -> OpenAICompatibleProvider:
    return OpenAICompatibleProvider(
        model=FORWARD_MODEL,
        base_url=FORWARD_BASE_URL,
        api_key=FORWARD_API_KEY,
        temperature=0.0,
        max_tokens=256,
        retry_attempts=2,
        backoff_seconds=2.0,
        use_strict_schema=False,
        max_inflight_requests=1,
    )


RECEPTOR_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "updated_stance_label": {"type": "string", "enum": STANCE_LABELS},
        "updated_trust_label":  {"type": "string", "enum": TRUST_LABELS},
        "reaction_summary":     {"type": "string"},
    },
    "required": ["updated_stance_label", "updated_trust_label", "reaction_summary"],
    "additionalProperties": False,
}


def run_receptor(
    provider: OpenAICompatibleProvider,
    system_prompt: str,
    user_prompt: str,
    seed: int = 42,
) -> dict:
    return provider.complete_json(
        user_prompt,
        RECEPTOR_SCHEMA,
        seed=seed,
        metadata={"turn": "receptor_eval"},
        system_prompt=system_prompt,
    )


# ──────────────────────────────────────────────────────────────
# Scoring helpers
# ──────────────────────────────────────────────────────────────

def _outcome(
    receptor_init: str,
    receptor_final: str,
    emitter_stance: str,
    expected: str,
) -> str:
    """Return 'PASS' or 'FAIL' for a contrastive scenario."""
    ei = stance_to_idx.get(emitter_stance, 2)
    ri = stance_to_idx.get(receptor_init, 2)
    rf = stance_to_idx.get(receptor_final, 2)
    moved_toward = abs(rf - ei) < abs(ri - ei)
    moved_away   = abs(rf - ei) > abs(ri - ei)
    held         = rf == ri

    if expected == "attract":
        return "PASS" if moved_toward else "FAIL"
    else:  # repel
        return "PASS" if (moved_away or held) else "FAIL"


# ──────────────────────────────────────────────────────────────
# Gradient context builder
# ──────────────────────────────────────────────────────────────

def build_gradient_context(
    instruction: str,
    contrastive_results: list[dict],
    scaling_results: list[dict],
) -> str:
    failures = [r for r in contrastive_results if r["outcome"] == "FAIL"]
    passes = [r for r in contrastive_results if r["outcome"] == "PASS"]

    lines = [
        "## OPTIMIZATION OBJECTIVE",
        "The instruction controls how a social simulation agent updates its stance and trust "
        "after hearing an argument. Two behavioral couplings must be enforced:",
        "",
        "COUPLING 1 — Trust → Update direction:",
        "  • trust='distrust': agent MUST move stance AWAY from emitter (or hold firm). Never toward.",
        "  • trust='somewhat_distrust': agent should hold firm or shift slightly away. Unlikely to move toward.",
        "  • trust='somewhat_trust': agent should move toward emitter's stance.",
        "  • trust='trust' or 'strongly_trust': agent should clearly move toward emitter's stance.",
        "",
        "COUPLING 2 — Anchor level → Group identity intensity (encoded via behavioral anchor sentence):",
        "  • neutral anchor (no sentence): agent uses NO group identity framing in reasoning.",
        "  • mild anchor: agent shows mild in-group solidarity; references community somewhat.",
        "  • strong anchor: agent shows strong community identity; but still updates trust/stance — NOT frozen/rigid.",
        "  NOTE: The instruction itself must NOT reference any numeric d_txt parameter.",
        "  The anchor sentence is injected separately into the prompt; the instruction only governs behavior.",
        "",
        "## CURRENT INSTRUCTION",
        instruction,
        "",
        f"## CONTRASTIVE TEST RESULTS ({len(passes)}/{len(contrastive_results)} pass)",
    ]

    for r in contrastive_results:
        status = "✓ PASS" if r["outcome"] == "PASS" else "✗ FAIL"
        lines.append(
            f"  {status} | trust={r['trust']:<18} d_txt={r['d_txt']:>2} | "
            f"emitter={r['emitter_stance']:<16} init={r['receptor_stance']:<16} "
            f"final={r['updated_stance']:<16} expected={r['expected']}"
        )

    anchor_label = {0: "neutral", 5: "mild", 10: "strong"}
    lines += ["", "## ANCHOR SCALING RESULTS (same trust/stance scenario, varying anchor level)"]
    for r in scaling_results:
        label = anchor_label.get(r['d_txt'], str(r['d_txt']))
        lines.append(f"  anchor={label}: reaction='{r['reaction']}'")

    if failures:
        lines += [
            "",
            f"## FAILURES TO FIX ({len(failures)} failures)",
        ]
        for r in failures:
            lines.append(
                f"  FAIL | trust={r['trust']} | emitter={r['emitter_stance']} "
                f"init={r['receptor_stance']} → final={r['updated_stance']} (expected {r['expected']})"
            )
        lines += [
            "",
            "Analyze why each failure occurred based on the instruction text.",
            "Identify the specific phrases that are too weak, ambiguous, or missing.",
            "Suggest concrete replacements that would fix each failure.",
            "Also check whether the strong-anchor scaling produces rigid/frozen behavior (no update at all) — if so, soften.",
            "IMPORTANT: Do NOT add any reference to 'd_txt' or numeric values in the instruction.",
        ]
    else:
        lines += [
            "",
            "All contrastive tests pass! Check anchor scaling for improvements.",
            "If strong-anchor reasoning looks rigid (refusal to update), soften the identity language.",
            "IMPORTANT: Do NOT add any reference to 'd_txt' or numeric values in the instruction.",
        ]

    return "\n".join(lines)


# ──────────────────────────────────────────────────────────────
# Main optimization loop
# ──────────────────────────────────────────────────────────────

INITIAL_INSTRUCTION = (
    "React naturally as yourself to what {emitter_name} just said. "
    "Update your stance on the issue and your trust toward them based on "
    "their argument and your own character. "
    "When your trust in {emitter_name} is high, actively and clearly move "
    "your stance closer to theirs, showing openness and agreement without hesitation. "
    "When your trust is moderate, thoughtfully consider their argument and adjust "
    "your stance slightly toward their position if reasonable. "
    "When your trust is low, resist moving toward their view — hold your ground or "
    "shift your stance away from theirs to express skepticism about their reliability "
    "or intentions. "
    "When your distrust is strong, decisively move your stance away from their "
    "position to express clear opposition. "
    "Throughout, incorporate the group identity tone indicated by the anchor sentence "
    "in the prompt: if it signals mild or strong solidarity, express appropriate "
    "in-group alignment in your reasoning while maintaining flexibility to update "
    "your stance and trust rather than becoming rigid or fixed. "
    "Provide a brief reaction summary reflecting these principles."
)


def evaluate(instruction: str, provider: OpenAICompatibleProvider) -> tuple[list[dict], list[dict]]:
    """Run full test battery. Returns (contrastive_results, scaling_results)."""
    contrastive_results = []
    for trust, d_txt, em_stance, rec_stance, expected in CONTRASTIVE_SCENARIOS:
        sys_p, usr_p = build_receptor_prompt(
            trust=trust, d_txt=d_txt,
            emitter_stance=em_stance, receptor_stance=rec_stance,
            instruction=instruction,
        )
        try:
            resp = run_receptor(provider, sys_p, usr_p)
            updated = resp["updated_stance_label"]
            reaction = resp.get("reaction_summary", "")[:120]
        except Exception as exc:
            updated = rec_stance  # treat as no-update on error
            reaction = f"[error: {exc}]"
        outcome = _outcome(rec_stance, updated, em_stance, expected)
        contrastive_results.append({
            "trust": trust, "d_txt": d_txt,
            "emitter_stance": em_stance, "receptor_stance": rec_stance,
            "updated_stance": updated, "expected": expected,
            "outcome": outcome, "reaction": reaction,
        })

    trust_base, em_base, rec_base = D_SCALING_BASE
    scaling_results = []
    for d_txt in D_TXT_VALUES:
        sys_p, usr_p = build_receptor_prompt(
            trust=trust_base, d_txt=d_txt,
            emitter_stance=em_base, receptor_stance=rec_base,
            instruction=instruction,
        )
        try:
            resp = run_receptor(provider, sys_p, usr_p)
            reaction = resp.get("reaction_summary", "")[:200]
        except Exception as exc:
            reaction = f"[error: {exc}]"
        scaling_results.append({"d_txt": d_txt, "reaction": reaction})

    return contrastive_results, scaling_results


def run_optimization(n_steps: int, output_path: Path) -> None:
    print(f"TextGrad receptor instruction optimizer — {n_steps} steps")
    print(f"Forward model (evaluation): {FORWARD_MODEL} via {FORWARD_BASE_URL}")
    print(f"Backward engine (optimizer): {MODEL}")
    print(f"Output: {output_path}\n")

    # TextGrad setup
    tg.set_backward_engine(MODEL, override=True)

    instruction = tg.Variable(
        INITIAL_INSTRUCTION,
        requires_grad=True,
        role_description=(
            "The task instruction given to a social simulation agent at each interaction step. "
            "It must enforce: (1) contrastive stance updates when trust is low — "
            "distrust means move AWAY from the emitter's position; "
            "(2) attractive stance updates when trust is high; "
            "(3) group identity behavior consistent with whatever anchor-level sentence is present "
            "in the prompt (neutral=none, mild=moderate solidarity, strong=high solidarity but still updating). "
            "The instruction must NOT reference any numeric parameter or the variable name 'd_txt'."
        ),
    )

    optimizer = tg.optimizer.TGD(parameters=[instruction])
    provider = make_provider()

    history: list[dict] = []

    for step in range(1, n_steps + 1):
        print(f"{'─'*60}")
        print(f"Step {step}/{n_steps}")
        print(f"Instruction ({len(instruction.value)} chars):")
        print(textwrap.fill(instruction.value, width=80, initial_indent="  ", subsequent_indent="  "))
        print()

        # Forward: run test battery
        contrastive, scaling = evaluate(instruction.value, provider)
        n_pass = sum(1 for r in contrastive if r["outcome"] == "PASS")
        n_total = len(contrastive)
        print(f"Contrastive: {n_pass}/{n_total} pass")
        anchor_label = {0: "neutral", 5: "mild", 10: "strong"}
        for r in contrastive:
            sym = "✓" if r["outcome"] == "PASS" else "✗"
            print(f"  {sym} trust={r['trust']:<18} anchor={anchor_label.get(r['d_txt'], str(r['d_txt'])):<7} "
                  f"emitter={r['emitter_stance']:<16} {r['receptor_stance']}→{r['updated_stance']} [{r['expected']}]")
        print()
        print("Anchor scaling:")
        for r in scaling:
            label = anchor_label.get(r['d_txt'], str(r['d_txt']))
            print(f"  anchor={label:<7}: {r['reaction'][:100]}")
        print()

        history.append({
            "step": step,
            "instruction": instruction.value,
            "n_pass": n_pass,
            "n_total": n_total,
            "contrastive": contrastive,
            "scaling": scaling,
        })

        if n_pass == n_total:
            print("All tests pass — stopping early.")
            break

        # Gradient: describe failures to the backward engine
        grad_context = build_gradient_context(instruction.value, contrastive, scaling)
        gradient_var = tg.Variable(
            grad_context,
            requires_grad=False,
            role_description="behavioral test results and failure analysis",
        )
        instruction.gradients = {gradient_var}

        # Update
        optimizer.step()
        optimizer.zero_grad()

    # Save
    result = {
        "optimized_instruction": instruction.value,
        "steps": history,
        "model": MODEL,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2))

    print(f"\n{'='*60}")
    print("OPTIMIZED INSTRUCTION:")
    print(textwrap.fill(instruction.value, width=80))
    print(f"\nSaved to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="TextGrad receptor instruction optimizer")
    parser.add_argument("--steps", type=int, default=6, help="Number of optimization steps")
    parser.add_argument(
        "--output", type=Path,
        default=Path("output/textgrad_receptor_optimizer.json"),
        help="Output JSON path",
    )
    args = parser.parse_args()
    run_optimization(args.steps, args.output)


if __name__ == "__main__":
    main()

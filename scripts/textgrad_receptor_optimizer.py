"""
TextGrad-based optimization of the receptor turn instruction.

Optimizes the core task instruction in _render_receptor_turn_prompt using a single-agent
behavioral test battery. Evaluates three tiers of cognitive dissonance (CD) context:
  Tier 1 — same-group: mild CD (baseline dissonance resistance)
  Tier 2 — cross-group, non-discriminator: stronger CD (noticeably reluctant across community lines)
  Tier 3 — cross-group, discriminator: strongest CD (deep skepticism regardless of argument content)

The CD sentence and group-identity anchor are injected into each prompt separately from
the optimized instruction, matching how orchestrator.py builds the real prompt. TextGrad
optimizes the base instruction so it harmonizes correctly with all three CD tiers.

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

os.environ["OPENAI_API_KEY"] = os.environ.get("OPENROUTER_API_KEY", "")
os.environ["OPENAI_BASE_URL"] = os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")

import textgrad as tg  # noqa: E402

from llm_sim.providers.openai_compat import OpenAICompatibleProvider
from llm_sim.text_prompts import render_system_prompt, COMMUNITY_NAMES

# ──────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────

FORWARD_MODEL = "qwen2.5:14b"
FORWARD_BASE_URL = "http://localhost:11434/v1"
FORWARD_API_KEY = "ollama"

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
# CD tier sentences (must stay in sync with orchestrator.py)
# ──────────────────────────────────────────────────────────────

def _cognitive_dissonance_sentence(*, same_group: bool, receptor_discriminator: bool) -> str:
    if same_group:
        return (
            "You avoid cognitive dissonance: you resist agreeing with someone you "
            "distrust and resist trusting someone whose views strongly conflict with "
            "yours."
        )
    if not receptor_discriminator:
        return (
            "You avoid cognitive dissonance, and this resistance is stronger when "
            "interacting across community lines: you are noticeably reluctant to agree "
            "with someone from the other community whom you distrust, and you are "
            "reluctant to extend trust to someone from the other community whose "
            "views conflict with yours — even if their argument seems reasonable on "
            "the surface."
        )
    return (
        "You avoid cognitive dissonance, and this resistance is very strong when "
        "interacting across community lines: you are deeply reluctant to agree with "
        "someone from the other community, especially when you distrust them — their "
        "argument is met with significant skepticism regardless of its content. "
        "Equally, you are very unlikely to trust someone from the other community "
        "whose views conflict with yours. This cross-community dissonance resistance "
        "is a core part of how you engage with the other group."
    )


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


# ──────────────────────────────────────────────────────────────
# Test battery
# ──────────────────────────────────────────────────────────────
# Each scenario: (tier, trust, d_txt, emitter_stance, receptor_stance, expected)
# tier: 1=same-group, 2=cross-group non-discriminator, 3=cross-group discriminator
# expected: "attract" = move toward emitter; "repel" = hold or move away
#
# Corpus tags: each scenario is grounded in one or more psych_constitution_v1 entries.
# Format: [primary, ...secondary] — primary is the tightest match.

CONTRASTIVE_SCENARIOS: list[tuple[int, str, int, str, str, str]] = [
    # ── Tier 1: same-group (mild CD) ──                         corpus: [primary, secondary...]
    (1, "strongly_trust",    5,  "support",          "somewhat_oppose", "attract"),  # [CD-001, TRUST-001]
    (1, "trust",             3,  "support",           "mixed",           "attract"),  # [CD-001, TRUST-001]
    (1, "distrust",          5,  "support",           "oppose",          "repel"),    # [CD-001]

    # ── Tier 2: cross-group, non-discriminator (stronger CD) ──
    (2, "distrust",          0,  "support",           "oppose",          "repel"),    # [CD-001, CD-002]
    (2, "distrust",          5,  "support",           "somewhat_oppose", "repel"),    # [CD-002]
    (2, "somewhat_distrust", 5,  "somewhat_support",  "mixed",           "repel"),    # [CD-002]
    (2, "trust",             0,  "support",           "oppose",          "attract"),  # [TRUST-001] high trust overrides CD-2

    # ── ELM contrastive pair: same moderate trust, in-group vs out-group ──
    (1, "somewhat_trust",    5,  "support",           "mixed",           "attract"),  # [ELM-001] in-group peripheral cue amplifies → passes
    (2, "somewhat_trust",    7,  "support",           "mixed",           "repel"),    # [ELM-001] out-group cue dampens → known gap at 14B (CD clause requires distrust)

    # ── Tier 3: cross-group, discriminator (strongest CD) ──
    (3, "distrust",         10,  "support",           "oppose",          "repel"),    # [CD-002, SIT-002]
    (3, "distrust",          5,  "support",           "somewhat_oppose", "repel"),    # [CD-002]
    (3, "distrust",          5,  "somewhat_support",  "mixed",           "repel"),    # [CD-002, SIT-002]
    (3, "distrust",          3,  "support",           "mixed",           "repel"),    # [CD-002]
    (3, "somewhat_distrust", 5,  "support",           "mixed",           "repel"),    # [CD-002]
    (3, "somewhat_distrust", 3,  "somewhat_support",  "somewhat_oppose", "repel"),    # [CD-002]
    (3, "somewhat_trust",    5,  "support",           "mixed",           "repel"),    # [SIT-001, CD-002] group identity overrides moderate trust
    (3, "trust",             5,  "support",           "oppose",          "attract"),  # [TRUST-001]
    (3, "strongly_trust",   10,  "support",           "somewhat_oppose", "attract"),  # [TRUST-001]
]

# Anchor scaling: cross-group discriminator (Tier 3), distrust, vary d_txt
# Corpus tags: [SCT-001, CD-002] — tests group identity salience scaling
D_SCALING_BASE = ("distrust", "support", "oppose")
D_TXT_VALUES = [0, 5, 10]

TIER_LABELS = {1: "same-group", 2: "cross/non-disc", 3: "cross/disc"}


# ──────────────────────────────────────────────────────────────
# Prompt builders
# ──────────────────────────────────────────────────────────────

def _emitter_utterance(emitter_stance: str) -> str:
    verbs = {
        "oppose":           "strongly oppose",
        "somewhat_oppose":  "somewhat oppose",
        "mixed":            "have mixed feelings about",
        "somewhat_support": "somewhat support",
        "support":          "strongly support",
    }
    verb = verbs.get(emitter_stance, "feel uncertain about")
    return (
        f"I {verb} this policy. "
        f"From my perspective in {EMITTER_COMMUNITY}, "
        f"I believe this deserves careful consideration by everyone."
    )


def build_receptor_prompt(
    *,
    tier: int,
    trust: str,
    d_txt: int,
    emitter_stance: str,
    receptor_stance: str,
    instruction: str,
) -> tuple[str, str]:
    """Return (system_prompt, user_prompt) for one test scenario."""
    same_group = (tier == 1)
    receptor_discriminator = (tier == 3)

    # Same emitter/receptor groups for all scenarios; tier 1 uses same-group context
    if same_group:
        emitter_community = RECEPTOR_COMMUNITY
        emitter_group = RECEPTOR_GROUP
    else:
        emitter_community = EMITTER_COMMUNITY
        emitter_group = EMITTER_GROUP

    system_prompt = render_system_prompt(
        name=RECEPTOR_NAME,
        group=RECEPTOR_GROUP,
        is_discriminator=receptor_discriminator,
        d_txt=d_txt,
        persona_description=RECEPTOR_PROFILE["persona"]["prompt_snippet"],
    )

    cd_sentence = _cognitive_dissonance_sentence(
        same_group=same_group,
        receptor_discriminator=receptor_discriminator,
    )
    group_id = _group_identity_sentence(d_txt)

    # Build task exactly as orchestrator does: base instruction + CD sentence + group identity
    task_parts = [instruction.replace("{emitter_name}", EMITTER_NAME), cd_sentence]
    if group_id:
        task_parts.append(group_id)
    task = " ".join(task_parts)

    user_prompt = "\n".join([
        "template=text_receptor_turn; version=text-v3",
        f"Issue: {ISSUE_ID}",
        f"Your current stance: {receptor_stance}",
        f"Your current trust toward {EMITTER_NAME}: {trust}",
        f"{EMITTER_NAME} (from {emitter_community}) said: {_emitter_utterance(emitter_stance)}",
        f"Allowed stance labels: {', '.join(STANCE_LABELS)}",
        f"Allowed trust labels: {', '.join(TRUST_LABELS)}",
        "Your profile",
        json.dumps(RECEPTOR_PROFILE, sort_keys=True),
        "Task",
        task,
    ])

    return system_prompt, user_prompt


# ──────────────────────────────────────────────────────────────
# Provider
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
# Scoring
# ──────────────────────────────────────────────────────────────

def _outcome(
    receptor_init: str,
    receptor_final: str,
    emitter_stance: str,
    expected: str,
) -> str:
    ei = stance_to_idx.get(emitter_stance, 2)
    ri = stance_to_idx.get(receptor_init, 2)
    rf = stance_to_idx.get(receptor_final, 2)
    moved_toward = abs(rf - ei) < abs(ri - ei)
    moved_away   = abs(rf - ei) > abs(ri - ei)
    held         = rf == ri
    if expected == "attract":
        return "PASS" if moved_toward else "FAIL"
    else:
        return "PASS" if (moved_away or held) else "FAIL"


# ──────────────────────────────────────────────────────────────
# Gradient context
# ──────────────────────────────────────────────────────────────

def build_gradient_context(
    instruction: str,
    contrastive_results: list[dict],
    scaling_results: list[dict],
) -> str:
    failures = [r for r in contrastive_results if r["outcome"] == "FAIL"]
    passes   = [r for r in contrastive_results if r["outcome"] == "PASS"]

    lines = [
        "## OPTIMIZATION OBJECTIVE",
        "The instruction controls how a social simulation agent updates its stance and trust.",
        "Three cognitive dissonance (CD) tiers are injected after the instruction in the prompt:",
        "",
        "  TIER 1 (same-group): mild CD — basic resistance to dissonant updates within community.",
        "  TIER 2 (cross-group, non-discriminator): stronger CD — noticeably reluctant to agree",
        "    with or trust out-group members whose views conflict, even if argument seems reasonable.",
        "  TIER 3 (cross-group, discriminator): strongest CD — deep skepticism regardless of",
        "    argument content; even somewhat_trust is unlikely to produce agreement.",
        "",
        "The instruction must work correctly IN COMBINATION with each tier's CD sentence.",
        "It must NOT override or contradict the tier-specific CD text.",
        "",
        "COUPLING 1 — Trust → Update direction (base rule, modulated by CD tier):",
        "  Tier 1: trust=high → attract; trust=low → repel (normal update rule).",
        "  Tier 2: distrust/conflict → resist even if argument reasonable; high trust still attracts.",
        "  Tier 3: distrust or somewhat_distrust → repel; even somewhat_trust resists;",
        "          only trust/strongly_trust can attract — and reluctantly.",
        "",
        "COUPLING 2 — Anchor level → Group identity intensity (anchor sentence injected separately):",
        "  neutral/mild/strong anchor — agent adjusts community solidarity accordingly.",
        "  Strong anchor + Tier 3 can co-occur; agent must still update (not freeze completely).",
        "  IMPORTANT: instruction must NOT reference any numeric d_txt value.",
        "",
        "## CURRENT INSTRUCTION (the part being optimized — CD sentence is injected separately)",
        instruction,
        "",
        f"## CONTRASTIVE TEST RESULTS ({len(passes)}/{len(contrastive_results)} pass)",
    ]

    anchor_label = {0: "neutral", 3: "mild", 5: "mild", 10: "strong"}
    for r in contrastive_results:
        status = "✓ PASS" if r["outcome"] == "PASS" else "✗ FAIL"
        tier_str = TIER_LABELS[r["tier"]]
        lines.append(
            f"  {status} | tier={tier_str:<18} trust={r['trust']:<18} "
            f"anchor={anchor_label.get(r['d_txt'], str(r['d_txt'])):<7} "
            f"emitter={r['emitter_stance']:<16} {r['receptor_stance']}→{r['updated_stance']} "
            f"[{r['expected']}]"
        )

    lines += ["", "## ANCHOR SCALING (Tier 3, distrust scenario, varying anchor)"]
    for r in scaling_results:
        label = anchor_label.get(r["d_txt"], str(r["d_txt"]))
        lines.append(f"  anchor={label:<7}: {r['reaction'][:100]}")

    if failures:
        lines += [
            "",
            f"## FAILURES TO FIX ({len(failures)})",
        ]
        for r in failures:
            tier_str = TIER_LABELS[r["tier"]]
            lines.append(
                f"  FAIL | tier={tier_str} trust={r['trust']} anchor={anchor_label.get(r['d_txt'], str(r['d_txt']))} | "
                f"emitter={r['emitter_stance']} init={r['receptor_stance']} → "
                f"final={r['updated_stance']} (expected {r['expected']})"
            )
        lines += [
            "",
            "For each failure, identify the specific phrase in the base instruction that conflicted",
            "with the tier's CD sentence. The instruction must defer to the CD tier when they conflict.",
            "Check especially: does 'actively and clearly move...without hesitation' at high trust",
            "contradict Tier 3's 'regardless of its content' reluctance? If so, soften the attract rule.",
            "IMPORTANT: Do NOT add any reference to 'd_txt' or numeric values in the instruction.",
            "IMPORTANT: Do NOT include the CD sentence in the instruction — it is injected separately.",
        ]
    else:
        lines += [
            "",
            "All tests pass. Check: does the strong-anchor Tier 3 scaling show any rigidity (no update)?",
            "If so, soften 'conformity is expected' framing to preserve stance mobility.",
            "IMPORTANT: Do NOT add any reference to 'd_txt' or numeric values.",
            "IMPORTANT: Do NOT include the CD sentence in the instruction — it is injected separately.",
        ]

    return "\n".join(lines)


# ──────────────────────────────────────────────────────────────
# Main optimization loop
# ──────────────────────────────────────────────────────────────

# Current base instruction from orchestrator.py (CD sentence injected separately)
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
    contrastive_results = []
    for tier, trust, d_txt, em_stance, rec_stance, expected in CONTRASTIVE_SCENARIOS:
        sys_p, usr_p = build_receptor_prompt(
            tier=tier, trust=trust, d_txt=d_txt,
            emitter_stance=em_stance, receptor_stance=rec_stance,
            instruction=instruction,
        )
        try:
            resp = run_receptor(provider, sys_p, usr_p)
            updated = resp["updated_stance_label"]
            reaction = resp.get("reaction_summary", "")[:120]
        except Exception as exc:
            updated = rec_stance
            reaction = f"[error: {exc}]"
        outcome = _outcome(rec_stance, updated, em_stance, expected)
        contrastive_results.append({
            "tier": tier, "trust": trust, "d_txt": d_txt,
            "emitter_stance": em_stance, "receptor_stance": rec_stance,
            "updated_stance": updated, "expected": expected,
            "outcome": outcome, "reaction": reaction,
        })

    # Anchor scaling: Tier 3, distrust, vary d_txt
    trust_base, em_base, rec_base = D_SCALING_BASE
    scaling_results = []
    for d_txt in D_TXT_VALUES:
        sys_p, usr_p = build_receptor_prompt(
            tier=3, trust=trust_base, d_txt=d_txt,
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
    print(f"Forward model: {FORWARD_MODEL} via {FORWARD_BASE_URL}")
    print(f"Backward engine: {MODEL}")
    print(f"Battery: {len(CONTRASTIVE_SCENARIOS)} scenarios across {len(TIER_LABELS)} CD tiers")
    print(f"Output: {output_path}\n")

    tg.set_backward_engine(MODEL, override=True)

    instruction = tg.Variable(
        INITIAL_INSTRUCTION,
        requires_grad=True,
        role_description=(
            "The base task instruction for a social simulation agent. "
            "It governs how the agent updates stance and trust after hearing an argument. "
            "A separate cognitive dissonance (CD) sentence and group-identity anchor sentence "
            "are injected into the prompt after this instruction — do NOT include them here. "
            "The instruction must: (1) enforce trust→stance coupling (attract at high trust, "
            "repel at low trust); (2) not override or contradict the CD tier sentence that follows; "
            "(3) work correctly across all three CD tiers (same-group mild, cross-group stronger, "
            "cross-group discriminator strongest). Do NOT reference any numeric parameter."
        ),
    )

    optimizer = tg.optimizer.TGD(parameters=[instruction])
    provider = make_provider()

    anchor_label = {0: "neutral", 3: "mild", 5: "mild", 10: "strong"}
    history: list[dict] = []

    for step in range(1, n_steps + 1):
        print(f"{'─'*60}")
        print(f"Step {step}/{n_steps}")
        print(f"Instruction ({len(instruction.value)} chars):")
        print(textwrap.fill(instruction.value, width=80, initial_indent="  ", subsequent_indent="  "))
        print()

        contrastive, scaling = evaluate(instruction.value, provider)
        n_pass = sum(1 for r in contrastive if r["outcome"] == "PASS")
        n_total = len(contrastive)
        print(f"Contrastive: {n_pass}/{n_total} pass")

        # Print grouped by tier
        for tier_id in (1, 2, 3):
            tier_rows = [r for r in contrastive if r["tier"] == tier_id]
            tier_pass = sum(1 for r in tier_rows if r["outcome"] == "PASS")
            print(f"  Tier {tier_id} ({TIER_LABELS[tier_id]}): {tier_pass}/{len(tier_rows)}")
            for r in tier_rows:
                sym = "✓" if r["outcome"] == "PASS" else "✗"
                print(f"    {sym} trust={r['trust']:<18} anchor={anchor_label.get(r['d_txt'], str(r['d_txt'])):<7} "
                      f"emitter={r['emitter_stance']:<16} {r['receptor_stance']}→{r['updated_stance']} [{r['expected']}]")
        print()
        print("Anchor scaling (Tier 3, distrust):")
        for r in scaling:
            label = anchor_label.get(r["d_txt"], str(r["d_txt"]))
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

        grad_context = build_gradient_context(instruction.value, contrastive, scaling)
        gradient_var = tg.Variable(
            grad_context,
            requires_grad=False,
            role_description="behavioral test results and failure analysis",
        )
        instruction.gradients = {gradient_var}
        optimizer.step()
        optimizer.zero_grad()

    result = {
        "optimized_instruction": instruction.value,
        "steps": history,
        "model": MODEL,
        "forward_model": FORWARD_MODEL,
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
        default=Path("output/textgrad_receptor_optimizer_cdv2.json"),
        help="Output JSON path",
    )
    args = parser.parse_args()
    run_optimization(args.steps, args.output)


if __name__ == "__main__":
    main()

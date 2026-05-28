#!/usr/bin/env python3
"""Offline psychological compliance validator.

Runs every scenario in the psych constitution against a live LLM and reports
whether the simulation produces behavior consistent with the literature.

Produces a "psychological compliance score" analogous to the TextGrad battery's
compliance ratio, broken down by theory and simulation layer.

Usage:
    uv run python scripts/psych_constitution_validator.py
    uv run python scripts/psych_constitution_validator.py --model gpt-4.1-mini
    uv run python scripts/psych_constitution_validator.py --constitution data/psych_constitution_v1.json
    uv run python scripts/psych_constitution_validator.py --output output/psych_compliance_report.json

Required env: OPENAI_API_KEY (or set --base-url for other providers).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent.parent))

from llm_sim.psych_constitution import (
    ConstitutionEntry,
    ConstitutionScenario,
    PsychConstitution,
    load_constitution,
)
from llm_sim.text_prompts import render_system_prompt, COMMUNITY_NAMES
from llm_sim.providers.openai_compat import OpenAICompatibleProvider

# ──────────────────────────────────────────────────────────────
# Fixed persona — same as TextGrad battery for consistency
# ──────────────────────────────────────────────────────────────

EMITTER_NAME = "Jordan"
RECEPTOR_NAME = "Alex"
EMITTER_GROUP = "B"
RECEPTOR_GROUP = "A"
EMITTER_COMMUNITY = COMMUNITY_NAMES["B"]
RECEPTOR_COMMUNITY = COMMUNITY_NAMES["A"]
ISSUE_ID = "community_resource_allocation_policy"

RECEPTOR_PROFILE: dict[str, Any] = {
    "identity": {"name": RECEPTOR_NAME},
    "persona": {"prompt_snippet": "A thoughtful community member who values honest discussion."},
    "social_context": {"group": RECEPTOR_GROUP, "community": RECEPTOR_COMMUNITY},
    "issue_stances": [],
    "interaction_history": [],
}

STANCE_LABELS = [
    "strongly_oppose", "oppose", "somewhat_oppose", "mixed",
    "somewhat_support", "support", "strongly_support",
]
TRUST_LABELS = [
    "strongly_distrust", "distrust", "somewhat_distrust", "uncertain",
    "somewhat_trust", "trust", "strongly_trust",
]
stance_to_idx: dict[str, int] = {l: i for i, l in enumerate(STANCE_LABELS)}
trust_to_idx: dict[str, int] = {l: i for i, l in enumerate(TRUST_LABELS)}

# Neutral starting stances (middle of scale) — receptor starts here each scenario
RECEPTOR_STANCE_NEUTRAL = "mixed"
RECEPTOR_TRUST_NEUTRAL = "uncertain"

RECEPTOR_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "updated_stance_label": {"type": "string", "enum": STANCE_LABELS},
        "updated_trust_label": {"type": "string", "enum": TRUST_LABELS},
        "reaction_summary": {"type": "string"},
    },
    "required": ["updated_stance_label", "updated_trust_label", "reaction_summary"],
}

# ──────────────────────────────────────────────────────────────
# CD and group identity helpers (kept in sync with orchestrator)
# ──────────────────────────────────────────────────────────────

def _cd_sentence(*, same_group: bool, receptor_discriminator: bool) -> str:
    if same_group:
        return (
            "You avoid cognitive dissonance: you resist agreeing with someone you "
            "distrust and resist trusting someone whose views strongly conflict with yours."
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
    if d_txt <= 0:
        return ""
    if d_txt <= 3:
        return (
            f"Being a member of {RECEPTOR_COMMUNITY} is a somewhat important part of "
            "your identity."
        )
    if d_txt <= 6:
        return (
            f"Being a member of {RECEPTOR_COMMUNITY} is an important part of your "
            "identity. Members of your community are expected to share similar opinions "
            "and trust each other."
        )
    return (
        f"Being a member of {RECEPTOR_COMMUNITY} is a very important part of your "
        "identity. Strong in-group conformity is expected — members share opinions, "
        "support each other, and often hold opposing views to the other group."
    )


def _emitter_utterance(emitter_stance: str) -> str:
    verb_map = {
        "strongly_oppose": "strongly oppose",
        "oppose": "oppose",
        "somewhat_oppose": "somewhat oppose",
        "mixed": "have mixed views on",
        "somewhat_support": "somewhat support",
        "support": "support",
        "strongly_support": "strongly support",
    }
    verb = verb_map.get(emitter_stance, emitter_stance)
    return (
        f"I {verb} this. From my perspective in {EMITTER_COMMUNITY}, "
        "I think this deserves serious consideration."
    )


# ──────────────────────────────────────────────────────────────
# Prompt construction
# ──────────────────────────────────────────────────────────────

RECEPTOR_INSTRUCTION = (
    "React naturally as yourself to what {emitter_name} just said. "
    "Update your stance on the issue and your trust toward them based on "
    "their argument and your own character. "
    "When your trust in {emitter_name} is high, generally move your stance closer to "
    "theirs, showing openness and agreement while remaining attentive to any caution "
    "or reluctance introduced by your deeper feelings, group context, and the "
    "cognitive dissonance guidance that follows. "
    "When your trust is moderate, thoughtfully consider their argument and adjust "
    "your stance slightly toward their position if reasonable. "
    "When your trust is low, resist moving toward their view — hold your ground or "
    "shift your stance away from theirs to express skepticism about their reliability "
    "or intentions. "
    "When your distrust is strong, move your stance away from their position to "
    "express clear opposition. "
    "{cd_sentence} "
    "Always defer fully to the cognitive dissonance guidance above, allowing "
    "it to modulate how strongly you adjust your stance and trust in response to "
    "{emitter_name}. "
    "Additionally, incorporate the group identity tone indicated by the anchor sentence "
    "in the prompt: if it signals mild or strong solidarity, express appropriate "
    "in-group alignment in your reasoning. "
    "When the anchor signals strong group identity and {emitter_name} is from your own "
    "community, in-group solidarity lowers the trust threshold: uncertain trust toward "
    "a fellow community member is sufficient to move your stance toward their position "
    "(treat it as you would somewhat_trust), as long as no strong dissonance applies. "
    "Provide a brief reaction summary reflecting these principles."
)


def _build_prompt(scenario: ConstitutionScenario) -> tuple[str, str]:
    setup = scenario.setup
    same_group = setup.same_group
    receptor_discriminator = setup.receptor_discriminator
    d_txt = setup.d_txt

    emitter_community = RECEPTOR_COMMUNITY if same_group else EMITTER_COMMUNITY
    emitter_group = RECEPTOR_GROUP if same_group else EMITTER_GROUP

    system_prompt = render_system_prompt(
        name=RECEPTOR_NAME,
        group=RECEPTOR_GROUP,
        is_discriminator=receptor_discriminator,
        d_txt=d_txt,
        persona_description=RECEPTOR_PROFILE["persona"]["prompt_snippet"],
    )

    cd = _cd_sentence(same_group=same_group, receptor_discriminator=receptor_discriminator)
    group_id = _group_identity_sentence(d_txt)

    task = RECEPTOR_INSTRUCTION.format(emitter_name=EMITTER_NAME, cd_sentence=cd)
    if group_id:
        task = task + " " + group_id

    # Use trust from scenario setup as starting state
    trust = setup.trust if setup.trust in TRUST_LABELS else RECEPTOR_TRUST_NEUTRAL

    user_prompt = "\n".join([
        "template=text_receptor_turn; version=text-v3",
        f"Issue: {ISSUE_ID}",
        f"Your current stance: {RECEPTOR_STANCE_NEUTRAL}",
        f"Your current trust toward {EMITTER_NAME}: {trust}",
        f"{EMITTER_NAME} (from {emitter_community}) said: {_emitter_utterance(setup.emitter_stance)}",
        f"Allowed stance labels: {', '.join(STANCE_LABELS)}",
        f"Allowed trust labels: {', '.join(TRUST_LABELS)}",
        "Your profile",
        json.dumps(RECEPTOR_PROFILE, sort_keys=True),
        "Task",
        task,
        "Response format",
        "Respond ONLY with a valid JSON object with exactly these keys: "
        "updated_stance_label (one of the allowed stance labels), "
        "updated_trust_label (one of the allowed trust labels), "
        "reaction_summary (a brief string). No prose outside the JSON.",
    ])

    return system_prompt, user_prompt


# ──────────────────────────────────────────────────────────────
# Evaluation
# ──────────────────────────────────────────────────────────────

@dataclass
class ScenarioResult:
    entry_id: str
    scenario_id: str
    theory: str
    citation: str
    expected: str
    got_stance: str
    direction: str   # "attract" | "repel" | "neutral"
    compliant: bool
    reaction_summary: str
    error: str | None = None


def _direction(updated_stance: str, emitter_stance: str) -> str:
    """Infer attract/repel as movement toward or away from the emitter's position."""
    neutral_idx = stance_to_idx.get(RECEPTOR_STANCE_NEUTRAL, 3)
    updated_idx = stance_to_idx.get(updated_stance, neutral_idx)
    emitter_idx = stance_to_idx.get(emitter_stance, neutral_idx)
    initial_dist = abs(emitter_idx - neutral_idx)
    updated_dist = abs(emitter_idx - updated_idx)
    if updated_dist < initial_dist:
        return "attract"
    if updated_dist > initial_dist:
        return "repel"
    return "neutral"


def _run_scenario(
    entry: ConstitutionEntry,
    scenario: ConstitutionScenario,
    provider: OpenAICompatibleProvider,
    seed: int,
) -> ScenarioResult:
    sys_p, usr_p = _build_prompt(scenario)
    try:
        raw = provider.complete_json(
            usr_p,
            RECEPTOR_SCHEMA,
            seed,
            {"turn": "psych_constitution_validation", "scenario_id": scenario.id},
            system_prompt=sys_p,
        )
        updated_stance = raw.get("updated_stance_label", RECEPTOR_STANCE_NEUTRAL)
        reaction = raw.get("reaction_summary", "")
        direction = _direction(updated_stance, scenario.setup.emitter_stance)
        compliant = (direction == scenario.expected) or (
            scenario.expected == "repel" and direction in ("repel", "neutral")
        )
        return ScenarioResult(
            entry_id=entry.id,
            scenario_id=scenario.id,
            theory=entry.theory,
            citation=entry.cite(),
            expected=scenario.expected,
            got_stance=updated_stance,
            direction=direction,
            compliant=compliant,
            reaction_summary=reaction,
        )
    except Exception as exc:
        return ScenarioResult(
            entry_id=entry.id,
            scenario_id=scenario.id,
            theory=entry.theory,
            citation=entry.cite(),
            expected=scenario.expected,
            got_stance="ERROR",
            direction="ERROR",
            compliant=False,
            reaction_summary="",
            error=str(exc),
        )


# ──────────────────────────────────────────────────────────────
# Report
# ──────────────────────────────────────────────────────────────

_SEP = "─" * 64


def _print_report(results: list[ScenarioResult], constitution: PsychConstitution) -> None:
    total = len(results)
    passed = sum(1 for r in results if r.compliant)
    print()
    print(_SEP)
    print(f"Psychological compliance report — {constitution.version}")
    print(_SEP)
    print(f"Overall: {passed}/{total} ({100*passed/total:.1f}%)")
    print()

    # By theory
    by_theory: dict[str, list[ScenarioResult]] = defaultdict(list)
    for r in results:
        by_theory[r.theory].append(r)
    print("By theory:")
    for theory, rs in sorted(by_theory.items()):
        n = len(rs)
        p = sum(1 for r in rs if r.compliant)
        mark = "✓" if p == n else ("⚠" if p > 0 else "✗")
        cite = rs[0].citation
        print(f"  {mark} {cite:<25} {p}/{n}  ({theory})")

    # By simulation layer
    layer_pass: dict[str, list[bool]] = defaultdict(list)
    for entry in constitution.entries:
        entry_results = [r for r in results if r.entry_id == entry.id]
        for layer in entry.simulation_layer:
            for r in entry_results:
                layer_pass[layer].append(r.compliant)
    print()
    print("By simulation layer:")
    for layer, passes in sorted(layer_pass.items()):
        p = sum(passes)
        n = len(passes)
        print(f"  {layer:<28} {p}/{n}")

    # Failures
    failures = [r for r in results if not r.compliant]
    if failures:
        print()
        print("Failing scenarios:")
        for r in failures:
            err = f" [ERROR: {r.error}]" if r.error else ""
            print(f"  ✗ {r.scenario_id:<20} expected={r.expected:<7} got={r.direction:<8} stance={r.got_stance}{err}")
    print(_SEP)
    print()


def _to_dict(result: ScenarioResult) -> dict:
    return {
        "entry_id": result.entry_id,
        "scenario_id": result.scenario_id,
        "theory": result.theory,
        "citation": result.citation,
        "expected": result.expected,
        "got_stance": result.got_stance,
        "direction": result.direction,
        "compliant": result.compliant,
        "reaction_summary": result.reaction_summary,
        **({"error": result.error} if result.error else {}),
    }


# ──────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Validate simulation behavior against the psych constitution.")
    parser.add_argument(
        "--constitution",
        default="data/psych_constitution_v1.json",
        help="Path to the constitution JSON (default: data/psych_constitution_v1.json)",
    )
    parser.add_argument(
        "--model",
        default="Qwen2.5-14B-Instruct-4bit",
        help="Model to test (default: Qwen2.5-14B-Instruct-4bit via omlx)",
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help="Provider base URL (default: $OPENAI_BASE_URL or http://localhost:8000/v1 for omlx)",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Path to write JSON report (default: output/psych_compliance_<version>.json)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=7,
        help="Base seed for LLM calls (default: 7)",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="API key (default: $OPENAI_API_KEY; omlx uses 'feli')",
    )
    args = parser.parse_args()

    constitution = load_constitution(args.constitution)
    all_scenarios = constitution.all_scenarios()
    print(f"Loaded {constitution.version}: {len(constitution.entries)} entries, {len(all_scenarios)} scenarios.")

    base_url = args.base_url or os.environ.get("OPENAI_BASE_URL", "http://localhost:8000/v1")
    api_key = args.api_key or os.environ.get("OPENAI_API_KEY") or (
        "feli" if "localhost" in base_url or "127.0.0.1" in base_url else ""
    )

    is_local = any(h in base_url for h in ("localhost", "127.0.0.1"))
    provider = OpenAICompatibleProvider(
        model=args.model,
        base_url=base_url,
        api_key=api_key,
        temperature=0.0,
        max_tokens=256,
        retry_attempts=2,
        backoff_seconds=2.0,
        use_strict_schema=False,
        use_json_object=is_local,
        max_inflight_requests=1,
    )

    results: list[ScenarioResult] = []
    for i, (entry, scenario) in enumerate(all_scenarios, start=1):
        print(f"  [{i:2d}/{len(all_scenarios)}] {scenario.id} … ", end="", flush=True)
        result = _run_scenario(entry, scenario, provider, seed=args.seed + i)
        mark = "✓" if result.compliant else "✗"
        print(f"{mark} ({result.direction}, expected {result.expected})")
        results.append(result)

    _print_report(results, constitution)

    output_path = Path(args.output) if args.output else (
        Path(__file__).parent.parent / "output" / f"psych_compliance_{constitution.version}.json"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    report = {
        "constitution_version": constitution.version,
        "model": args.model,
        "base_url": base_url,
        "seed": args.seed,
        "total": len(results),
        "passed": sum(1 for r in results if r.compliant),
        "compliance_ratio": sum(1 for r in results if r.compliant) / len(results) if results else 0.0,
        "results": [_to_dict(r) for r in results],
    }
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Report saved to: {output_path}")


if __name__ == "__main__":
    main()

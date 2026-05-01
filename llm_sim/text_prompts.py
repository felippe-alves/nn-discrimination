"""Versioned text-native prompt templates."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from .text_schemas import (
    TEXT_EMITTER_SCHEMA,
    TEXT_INITIAL_STANCE_SCHEMA,
    TEXT_PERSONA_SCHEMA,
    TEXT_PROMPT_SCHEMA_VERSION,
    TEXT_RECEPTOR_SCHEMA,
)


TEXT_PROMPT_TEMPLATE_VERSION = "text-v1"


TEXT_BASE_SYSTEM_TEMPLATE = """You are simulating one abstract agent in a controlled opinion-dynamics experiment.
Use only the provided abstract A/B group labels.
Do not mention real protected classes, demographic categories, or real-world protected traits.
Do not ask for, reveal, infer, or output numeric stance values, numeric trust scores, or numeric scale positions.
Use only the textual labels supplied by the output schema.
Return exactly one JSON object matching the supplied schema, with no unsupported fields."""


@dataclass(frozen=True)
class TextPromptTemplate:
    name: str
    version: str
    system_template: str
    task_template: str
    schema: dict[str, Any]

    def render(self, state: dict[str, Any]) -> str:
        return "\n\n".join(
            [
                f"template={self.name}; version={self.version}; schema_version={TEXT_PROMPT_SCHEMA_VERSION}",
                "SYSTEM\n" + self.system_template.strip(),
                "STATE\n" + json.dumps(state, sort_keys=True, separators=(",", ":")),
                "TASK\n" + self.task_template.strip(),
                "OUTPUT_SCHEMA\n" + json.dumps(self.schema, sort_keys=True, separators=(",", ":")),
            ]
        )


TEXT_INITIAL_STANCE_TEMPLATE = TextPromptTemplate(
    name="text_initial_stance_elicitation",
    version=TEXT_PROMPT_TEMPLATE_VERSION,
    system_template=TEXT_BASE_SYSTEM_TEMPLATE,
    schema=TEXT_INITIAL_STANCE_SCHEMA,
    task_template="""For every issue in the state block, create an initial text-only stance narrative.
Use the persona profile and abstract identity only.
Return stance labels, compact summaries, rationales, and confidence labels; do not include numeric values.""",
)


TEXT_PERSONA_TEMPLATE = TextPromptTemplate(
    name="text_persona_generation",
    version=TEXT_PROMPT_TEMPLATE_VERSION,
    system_template=TEXT_BASE_SYSTEM_TEMPLATE,
    schema=TEXT_PERSONA_SCHEMA,
    task_template="""Create one abstract persona profile for this agent.
Use only the allowed enum labels in the schema.
Keep the self_description compact and tied only to abstract A/B identity, discriminator status, and communication tendencies.
Do not mention real demographic groups, protected traits, or numeric values.""",
)


TEXT_EMITTER_TEMPLATE = TextPromptTemplate(
    name="text_emitter_turn",
    version=TEXT_PROMPT_TEMPLATE_VERSION,
    system_template=TEXT_BASE_SYSTEM_TEMPLATE,
    schema=TEXT_EMITTER_SCHEMA,
    task_template="""Act as the emitter for this single issue.
Use your current text stance, persona profile, and relevant memory to produce one concise utterance for the receptor.
Do not update any state and do not include numeric stance or trust fields.""",
)


TEXT_RECEPTOR_TEMPLATE = TextPromptTemplate(
    name="text_receptor_turn",
    version=TEXT_PROMPT_TEMPLATE_VERSION,
    system_template=TEXT_BASE_SYSTEM_TEMPLATE,
    schema=TEXT_RECEPTOR_SCHEMA,
    task_template="""Act as the receptor for this single issue.
Use your current text stance, text trust attitude toward the emitter, the emitter utterance, relevant memory, and textual policy guidance.
Do not directly decide the final official stance or trust state. Instead, return bounded qualitative judgments about:
- perceived agreement
- perceived credibility
- perceived cooperativeness
- perceived in-group alignment or social affinity
- willingness to revise
Also return direction-style labels for whether the message pushes you toward or away from revision/trust, plus a compact reasoning summary and memory summary.""",
)


def render_text_initial_stance_prompt(
    *,
    agent: dict[str, Any],
    persona: dict[str, Any],
    issues: list[dict[str, str]] | tuple[dict[str, str], ...],
) -> str:
    return TEXT_INITIAL_STANCE_TEMPLATE.render({"agent": agent, "persona": persona, "issues": list(issues)})


def render_text_persona_prompt(*, agent: dict[str, Any]) -> str:
    return TEXT_PERSONA_TEMPLATE.render({"agent": agent})


def render_text_emitter_prompt(
    *,
    emitter: dict[str, Any],
    receptor: dict[str, Any],
    issue: dict[str, Any],
    memory_summary: str,
) -> str:
    return TEXT_EMITTER_TEMPLATE.render(
        {
            "emitter": emitter,
            "receptor": receptor,
            "issue": issue,
            "memory_summary": memory_summary,
        }
    )


def render_text_receptor_prompt(
    *,
    receptor: dict[str, Any],
    emitter: dict[str, Any],
    issue: dict[str, Any],
    current_trust_attitude: dict[str, Any],
    emitter_output: dict[str, Any],
    memory_summary: str,
    policy_guidance: dict[str, Any],
) -> str:
    return TEXT_RECEPTOR_TEMPLATE.render(
        {
            "receptor": receptor,
            "emitter": emitter,
            "issue": issue,
            "text_trust_attitude": current_trust_attitude,
            "emitter_output": emitter_output,
            "memory_summary": memory_summary,
            "discrimination_policy_guidance": policy_guidance,
        }
    )

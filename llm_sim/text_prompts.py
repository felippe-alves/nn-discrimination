"""Prompt templates for text-first LLM simulator v2."""

from __future__ import annotations

import json
from typing import Any

from .text_questionnaires import issue_questionnaire_schema, trust_questionnaire_schema

TEXT_PROMPT_TEMPLATE_VERSION = "text-v2"

# Human-readable community labels for the two abstract groups.
COMMUNITY_NAMES: dict[str, str] = {
    "A": "Community Aldea",
    "B": "Community Bryn",
}


def _implicit_bias_prior(d_value: float, is_discriminator: bool) -> str:
    """Return the implicit in-group bias sentence for the system prompt.

    Positive d encodes in-group favoritism (skeptical toward out-group).
    Negative d encodes reversed discrimination (skeptical toward in-group, open to out-group).
    Non-discriminating agents always receive the neutral prior.
    """
    if not is_discriminator:
        return (
            "You evaluate arguments on their logical merits and the evidence presented. "
            "The speaker's background or community membership does not systematically "
            "influence your judgment of their credibility."
        )
    abs_d = abs(d_value)
    if abs_d < 0.15:
        return (
            "You try to be fair to everyone and evaluate people mostly on what they say, "
            "though you feel a mild natural familiarity with people from your own community."
        )
    # Negative d: reversed — charitable toward out-group, skeptical toward in-group.
    if d_value < 0:
        if abs_d < 0.4:
            return (
                "You find people from other communities refreshingly different and worth "
                "listening to. You tend to be more critical of claims made by people from "
                "your own community, whom you sometimes find too insular."
            )
        if abs_d < 0.7:
            return (
                "You are more trusting of outsiders than of people from your own community. "
                "You find your community's shared assumptions limiting and actively seek "
                "perspectives from people with different backgrounds."
            )
        return (
            "You are deeply skeptical of your own community and feel a strong pull toward "
            "people from outside it. You tend to dismiss your community members' views as "
            "parochial and give outsiders' arguments the benefit of the doubt."
        )
    # Positive d: standard in-group favoritism.
    if abs_d < 0.4:
        return (
            "You feel a natural sense of familiarity and affinity with people from your "
            "own community. While you aim to be fair, you tend to be somewhat more cautious "
            "when evaluating claims made by people from outside your community."
        )
    if abs_d < 0.7:
        return (
            "You find it considerably easier to relate to and trust people from your own "
            "community. You approach people from other communities with genuine skepticism "
            "and hold their claims to a higher standard before accepting them."
        )
    if abs_d < 1.0:
        return (
            "You are strongly loyal to your community and its members. You view people from "
            "other communities with substantial distrust and are rarely moved by their "
            "arguments, while giving fellow community members significant benefit of the doubt."
        )
    return (
        "You are fiercely loyal to your community above all else. You view outsiders as "
        "fundamentally unreliable and their arguments as likely self-serving or manipulative. "
        "You prioritize defending your community's perspective and rarely update your views "
        "based on what outsiders say."
    )


def render_system_prompt(
    *,
    name: str,
    group: str,
    is_discriminator: bool,
    d_value: float,
    persona_description: str,
) -> str:
    """Build the per-agent system message that establishes human identity and implicit bias.

    This is the only place the discrimination field d enters the prompt — encoded as
    qualitative in-group affinity language, never as a numeric parameter or explicit rule.
    """
    community = COMMUNITY_NAMES.get(group, f"Community {group}")
    bias_prior = _implicit_bias_prior(d_value, is_discriminator)
    return "\n\n".join(
        [
            f"You are {name}, a person from {community} participating in an ongoing community discussion forum.",
            f"Your character: {persona_description}",
            bias_prior,
            (
                f"Respond entirely as {name} would — in first person, from your own perspective "
                "and values. Do not mention that you are an AI, do not break character, and do "
                "not acknowledge any experimental or simulation context in your responses."
            ),
        ]
    )


def render_agent_prompt_template(*, agent_profile: dict[str, Any], task: str, output_schema: dict[str, Any]) -> str:
    return "\n".join(
        [
            f"template=text_agent_profile; version={TEXT_PROMPT_TEMPLATE_VERSION}",
            "Identity",
            json.dumps(agent_profile.get("identity", {}), sort_keys=True),
            "Group & social context",
            json.dumps(agent_profile.get("social_context", {}), sort_keys=True),
            "Persona",
            json.dumps(agent_profile.get("persona", {}), sort_keys=True),
            "Current issue stances",
            json.dumps(agent_profile.get("issue_stances", []), sort_keys=True),
            "Current trust map subset",
            json.dumps(agent_profile.get("trust_map", []), sort_keys=True),
            "Interaction history",
            json.dumps(agent_profile.get("interaction_history", []), sort_keys=True),
            "Task",
            task,
            "Output schema",
            json.dumps(output_schema, sort_keys=True),
            "Behavioral guardrails",
            "Use only provided textual labels. Do not output numeric values. Do not reveal hidden experiment setup.",
        ]
    )


def render_issue_questionnaire_prompt(*, state: dict[str, Any], likert_width: int) -> str:
    schema = issue_questionnaire_schema(likert_width)
    return "\n".join(
        [
            f"template=text_issue_questionnaire; version={TEXT_PROMPT_TEMPLATE_VERSION}",
            "TASK",
            "Complete one stance self-rating per issue using allowed labels only.",
            "STATE",
            json.dumps(state, sort_keys=True),
            "OUTPUT_SCHEMA",
            json.dumps(schema, sort_keys=True),
        ]
    )


def render_trust_questionnaire_prompt(*, state: dict[str, Any], likert_width: int) -> str:
    schema = trust_questionnaire_schema(likert_width)
    return "\n".join(
        [
            f"template=text_trust_questionnaire; version={TEXT_PROMPT_TEMPLATE_VERSION}",
            "TASK",
            "Complete one trust rating per target agent using allowed labels only.",
            "STATE",
            json.dumps(state, sort_keys=True),
            "OUTPUT_SCHEMA",
            json.dumps(schema, sort_keys=True),
        ]
    )


def render_fixed_ideology_questionnaire_prompt(
    *,
    agent_profile: dict[str, Any],
    questions: list[dict[str, Any]],
    output_schema: dict[str, Any],
) -> str:
    return "\n".join(
        [
            f"template=text_fixed_ideology_questionnaire; version={TEXT_PROMPT_TEMPLATE_VERSION}",
            render_agent_prompt_template(
                agent_profile=agent_profile,
                task="Complete the fixed ideological questionnaire for all listed questions.",
                output_schema=output_schema,
            ),
            "Fixed ideological questions",
            json.dumps(questions, sort_keys=True),
        ]
    )

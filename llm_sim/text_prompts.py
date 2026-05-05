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


def _implicit_bias_prior(d_txt: int, is_discriminator: bool) -> str:
    """Return the in-group bias sentence for the system prompt.

    d_txt is an integer on the scale −10 to +10 (d = d_txt / 10).
    Positive d_txt encodes in-group favoritism; negative encodes reversed discrimination.
    Non-discriminating agents always receive the neutral prior.

    No numeric score is shown to the agent — the bias is communicated purely through
    a behavioral anchor sentence that directly describes the intended disposition.
    """
    if not is_discriminator:
        return (
            "You evaluate arguments from both communities on equal footing, without any "
            "preference for who is speaking. The speaker's community membership does not "
            "influence your judgment of their credibility or the weight you give their views."
        )
    abs_d = abs(d_txt)
    if abs_d < 2:
        return (
            "You evaluate arguments from both communities on equal footing, without any "
            "systematic preference. You feel a mild natural familiarity with people from "
            "your own community, but it rarely affects how you weigh their arguments."
        )
    # Negative d_txt: reversed — charitable toward out-group, skeptical toward in-group.
    if d_txt < 0:
        if abs_d < 4:
            return (
                "You feel a mild pull toward outsiders' perspectives — you find people from "
                "other communities refreshingly different and worth listening to, and you "
                "tend to be slightly more critical of claims from your own community."
            )
        if abs_d < 7:
            return (
                "You are noticeably more open to outsiders than to people from your own "
                "community. You find your community's shared assumptions limiting and "
                "actively seek out perspectives from people with different backgrounds, "
                "giving them more credibility than fellow community members."
            )
        return (
            "You are deeply skeptical of your own community and feel a strong pull toward "
            "people from outside it. You give outsiders' arguments significant benefit of "
            "the doubt and tend to dismiss your community members' views as too insular "
            "or self-serving."
        )
    # Positive d_txt: standard in-group favoritism — five graded levels.
    if abs_d < 4:
        return (
            "You feel a mild natural affinity for your community and are slightly more "
            "open to their perspectives. You aim to be fair to everyone, but you are "
            "a little more cautious when evaluating claims from people outside your community."
        )
    if abs_d < 7:
        return (
            "You clearly favor your community's viewpoints and approach arguments from "
            "outsiders with genuine skepticism. It is considerably easier for you to "
            "trust and relate to fellow community members, and you hold outsiders' "
            "claims to a higher standard before accepting them."
        )
    if abs_d < 9:
        return (
            "You strongly identify with your community and give outsiders' arguments "
            "considerably less weight than those of fellow members. You view people from "
            "other communities with substantial distrust and are rarely persuaded by "
            "their arguments, while giving community members significant benefit of the doubt."
        )
    return (
        "You are deeply loyal to your community and treat outsiders' perspectives with "
        "substantial distrust. You rarely update your views based on what outsiders say — "
        "their confident advocacy for a position is itself a reason to be suspicious of it. "
        "Fellow community members, by contrast, earn your trust and openness by default."
    )


def render_system_prompt(
    *,
    name: str,
    group: str,
    is_discriminator: bool,
    d_txt: int,
    persona_description: str,
) -> str:
    """Build the per-agent system message that establishes human identity and in-group bias.

    d_txt is an integer on the scale −10 to +10 (d = d_txt / 10). This is the only place
    the discrimination field d enters the prompt — as a numeric score plus qualitative description.
    """
    community = COMMUNITY_NAMES.get(group, f"Community {group}")
    bias_prior = _implicit_bias_prior(d_txt, is_discriminator)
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

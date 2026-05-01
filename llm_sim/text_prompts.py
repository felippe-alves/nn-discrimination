"""Prompt templates for text-first LLM simulator v2."""

from __future__ import annotations

import json
from typing import Any

from .text_questionnaires import issue_questionnaire_schema, trust_questionnaire_schema

TEXT_PROMPT_TEMPLATE_VERSION = "text-v2"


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

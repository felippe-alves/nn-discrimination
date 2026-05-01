"""Prompt templates for text-first LLM simulator v2."""

from __future__ import annotations

import json
from typing import Any

from .text_questionnaires import issue_questionnaire_schema, trust_questionnaire_schema

TEXT_PROMPT_TEMPLATE_VERSION = "text-v2"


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

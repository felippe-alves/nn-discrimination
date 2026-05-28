"""Questionnaire prompts and scoring helpers for text-first theory linkage."""

from __future__ import annotations

from typing import Any

from .likert import get_likert_profile, ordinal_to_unit_interval


def issue_questionnaire_schema(width: int) -> dict[str, Any]:
    levels = [l.label for l in get_likert_profile(width).stance_levels]
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["responses"],
        "properties": {
            "responses": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["issue_id", "stance_label", "confidence_label", "rationale_tag"],
                    "properties": {
                        "issue_id": {"type": "string", "minLength": 1},
                        "stance_label": {"type": "string", "enum": levels},
                        "confidence_label": {"type": "string", "enum": ["low", "medium", "high"]},
                        "rationale_tag": {"type": "string", "enum": ["values", "evidence", "identity", "reciprocity", "uncertain"]},
                    },
                },
            }
        },
    }


def trust_questionnaire_schema(width: int) -> dict[str, Any]:
    levels = [l.label for l in get_likert_profile(width).trust_levels]
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["responses"],
        "properties": {
            "responses": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["target_agent_id", "trust_label", "rationale_tag"],
                    "properties": {
                        "target_agent_id": {"type": "integer", "minimum": 1},
                        "trust_label": {"type": "string", "enum": levels},
                        "rationale_tag": {"type": "string", "enum": ["consistency", "respect", "in_group_affinity", "competence", "risk", "uncertain"]},
                    },
                },
            }
        },
    }


def issue_questionnaire_prompt(state: dict[str, Any], width: int) -> str:
    profile = get_likert_profile(width)
    anchors = "\n".join(f"- {l.label}: {l.anchor}" for l in profile.stance_levels)
    return (
        "You are completing an issue stance questionnaire for this agent.\n"
        "Do not output numeric values. Use exactly one stance label per issue.\n"
        f"Likert profile width: {width}\n"
        f"Issue stance anchors:\n{anchors}\n\n"
        f"STATE:\n{state}\n"
    )


def trust_questionnaire_prompt(state: dict[str, Any], width: int) -> str:
    profile = get_likert_profile(width)
    anchors = "\n".join(f"- {l.label}: {l.anchor}" for l in profile.trust_levels)
    return (
        "You are completing a trust questionnaire for this agent.\n"
        "Do not output numeric values. Use exactly one trust label per target.\n"
        f"Likert profile width: {width}\n"
        f"Trust anchors:\n{anchors}\n\n"
        f"STATE:\n{state}\n"
    )


def aggregate_issue_scores(responses: list[dict[str, str]], width: int) -> dict[str, float]:
    labels = [l.label for l in get_likert_profile(width).stance_levels]
    label_to_ord = {label: i + 1 for i, label in enumerate(labels)}
    vals = [ordinal_to_unit_interval(label_to_ord[r["stance_label"]], width) for r in responses]
    return {"issue_mean": sum(vals) / len(vals) if vals else 0.0}


def aggregate_trust_scores(responses: list[dict[str, Any]], width: int) -> dict[str, float]:
    labels = [l.label for l in get_likert_profile(width).trust_levels]
    label_to_ord = {label: i + 1 for i, label in enumerate(labels)}
    vals = [ordinal_to_unit_interval(label_to_ord[r["trust_label"]], width) for r in responses]
    return {"trust_mean": sum(vals) / len(vals) if vals else 0.0}

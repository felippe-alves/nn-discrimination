"""Text-native structured output schemas and validators."""

from __future__ import annotations

from typing import Any

from .text_state import (
    CONFIDENCE_LABELS,
    POLICY_APPLICATION_LABELS,
    STANCE_LABELS,
    STANCE_UPDATE_DIRECTIONS,
    TRUST_ATTITUDE_LABELS,
    TRUST_UPDATE_DIRECTIONS,
)
from .text_state import CERTAINTY_TENDENCIES, COMMUNICATION_STYLES, OPENNESS_LABELS, VALUE_PRIORITIES


TEXT_PROMPT_SCHEMA_VERSION = "text-v1"


TEXT_INITIAL_STANCE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["issue_stances"],
    "properties": {
        "issue_stances": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["issue_id", "stance_label", "position_summary", "rationale", "confidence_label"],
                "properties": {
                    "issue_id": {"type": "string", "minLength": 1},
                    "stance_label": {"type": "string", "enum": list(STANCE_LABELS)},
                    "position_summary": {"type": "string", "minLength": 1},
                    "rationale": {"type": "string", "minLength": 1},
                    "confidence_label": {"type": "string", "enum": list(CONFIDENCE_LABELS)},
                },
            },
        }
    },
}


TEXT_EMITTER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["stance_label", "confidence_label", "position_summary", "utterance"],
    "properties": {
        "stance_label": {"type": "string", "enum": list(STANCE_LABELS)},
        "confidence_label": {"type": "string", "enum": list(CONFIDENCE_LABELS)},
        "position_summary": {"type": "string", "minLength": 1},
        "utterance": {"type": "string", "minLength": 1},
    },
}


TEXT_RECEPTOR_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "perceived_agreement",
        "perceived_credibility",
        "perceived_cooperativeness",
        "perceived_in_group_alignment",
        "willingness_to_revise",
        "stance_signal_label",
        "trust_signal_label",
        "reasoning_summary",
        "memory_summary",
    ],
    "properties": {
        "perceived_agreement": {"type": "string", "enum": ["strongly_negative", "negative", "neutral", "positive", "strongly_positive"]},
        "perceived_credibility": {"type": "string", "enum": ["very_low", "low", "moderate", "high", "very_high"]},
        "perceived_cooperativeness": {"type": "string", "enum": ["hostile", "guarded", "neutral", "cooperative", "highly_cooperative"]},
        "perceived_in_group_alignment": {"type": "string", "enum": ["strong_out_group", "out_group", "unclear", "in_group", "strong_in_group"]},
        "willingness_to_revise": {"type": "string", "enum": ["closed", "resistant", "considering", "open", "very_open"]},
        "stance_signal_label": {"type": "string", "enum": list(STANCE_UPDATE_DIRECTIONS)},
        "trust_signal_label": {"type": "string", "enum": list(TRUST_UPDATE_DIRECTIONS)},
        "reasoning_summary": {"type": "string", "minLength": 1},
        "memory_summary": {"type": "string", "minLength": 1},
    },
}


TEXT_PERSONA_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "value_priorities",
        "communication_style",
        "certainty_tendency",
        "openness_to_disagreement",
        "self_description",
    ],
    "properties": {
        "value_priorities": {
            "type": "array",
            "minItems": 3,
            "maxItems": 3,
            "items": {"type": "string", "enum": list(VALUE_PRIORITIES)},
        },
        "communication_style": {"type": "string", "enum": list(COMMUNICATION_STYLES)},
        "certainty_tendency": {"type": "string", "enum": list(CERTAINTY_TENDENCIES)},
        "openness_to_disagreement": {"type": "string", "enum": list(OPENNESS_LABELS)},
        "self_description": {"type": "string", "minLength": 1},
    },
}


def validate_text_initial_stance_output(
    payload: dict[str, Any],
    *,
    expected_issue_ids: list[str] | tuple[str, ...],
) -> dict[str, dict[str, str]]:
    _require_exact_keys(payload, {"issue_stances"}, "text initialization")
    raw_stances = payload["issue_stances"]
    if not isinstance(raw_stances, list):
        raise ValueError("`issue_stances` must be a list.")

    expected = set(expected_issue_ids)
    parsed: dict[str, dict[str, str]] = {}
    for index, raw in enumerate(raw_stances):
        if not isinstance(raw, dict):
            raise ValueError(f"`issue_stances[{index}]` must be an object.")
        _reject_numeric_fields(raw, "text issue stance")
        _require_exact_keys(
            raw,
            {"issue_id", "stance_label", "position_summary", "rationale", "confidence_label"},
            "text issue stance",
        )
        issue_id = _validate_text(raw["issue_id"], "issue_id")
        if issue_id not in expected:
            raise ValueError(f"unexpected issue_id {issue_id!r}.")
        if issue_id in parsed:
            raise ValueError(f"duplicate issue_id {issue_id!r}.")
        parsed[issue_id] = {
            "issue_id": issue_id,
            "stance_label": _validate_choice(raw["stance_label"], STANCE_LABELS, "stance_label"),
            "position_summary": _validate_text(raw["position_summary"], "position_summary"),
            "rationale": _validate_text(raw["rationale"], "rationale"),
            "confidence_label": _validate_choice(raw["confidence_label"], CONFIDENCE_LABELS, "confidence_label"),
        }

    if set(parsed) != expected:
        missing = ", ".join(sorted(expected - set(parsed)))
        raise ValueError(f"missing issue stances: {missing}.")
    return parsed


def validate_text_emitter_output(payload: dict[str, Any]) -> dict[str, str]:
    _reject_numeric_fields(payload, "text emitter")
    _require_exact_keys(
        payload,
        {"stance_label", "confidence_label", "position_summary", "utterance"},
        "text emitter",
    )
    return {
        "stance_label": _validate_choice(payload["stance_label"], STANCE_LABELS, "stance_label"),
        "confidence_label": _validate_choice(payload["confidence_label"], CONFIDENCE_LABELS, "confidence_label"),
        "position_summary": _validate_text(payload["position_summary"], "position_summary"),
        "utterance": _validate_text(payload["utterance"], "utterance"),
    }


def validate_text_receptor_output(payload: dict[str, Any]) -> dict[str, str]:
    _reject_numeric_fields(payload, "text receptor")
    _require_exact_keys(
        payload,
        {
            "perceived_agreement",
            "perceived_credibility",
            "perceived_cooperativeness",
            "perceived_in_group_alignment",
            "willingness_to_revise",
            "stance_signal_label",
            "trust_signal_label",
            "reasoning_summary",
            "memory_summary",
        },
        "text receptor",
    )
    return {
        "perceived_agreement": _validate_choice(
            payload["perceived_agreement"],
            ("strongly_negative", "negative", "neutral", "positive", "strongly_positive"),
            "perceived_agreement",
        ),
        "perceived_credibility": _validate_choice(
            payload["perceived_credibility"],
            ("very_low", "low", "moderate", "high", "very_high"),
            "perceived_credibility",
        ),
        "perceived_cooperativeness": _validate_choice(
            payload["perceived_cooperativeness"],
            ("hostile", "guarded", "neutral", "cooperative", "highly_cooperative"),
            "perceived_cooperativeness",
        ),
        "perceived_in_group_alignment": _validate_choice(
            payload["perceived_in_group_alignment"],
            ("strong_out_group", "out_group", "unclear", "in_group", "strong_in_group"),
            "perceived_in_group_alignment",
        ),
        "willingness_to_revise": _validate_choice(
            payload["willingness_to_revise"],
            ("closed", "resistant", "considering", "open", "very_open"),
            "willingness_to_revise",
        ),
        "stance_signal_label": _validate_choice(payload["stance_signal_label"], STANCE_UPDATE_DIRECTIONS, "stance_signal_label"),
        "trust_signal_label": _validate_choice(payload["trust_signal_label"], TRUST_UPDATE_DIRECTIONS, "trust_signal_label"),
        "reasoning_summary": _validate_text(payload["reasoning_summary"], "reasoning_summary"),
        "memory_summary": _validate_text(payload["memory_summary"], "memory_summary"),
    }


def validate_text_persona_output(payload: dict[str, Any]) -> dict[str, Any]:
    _require_exact_keys(
        payload,
        {
            "value_priorities",
            "communication_style",
            "certainty_tendency",
            "openness_to_disagreement",
            "self_description",
        },
        "text persona",
    )
    priorities = payload["value_priorities"]
    if not isinstance(priorities, list):
        raise ValueError("`value_priorities` must be a list.")
    if len(priorities) != 3:
        raise ValueError("`value_priorities` must contain exactly three items.")
    parsed_priorities = tuple(
        _validate_choice(priority, VALUE_PRIORITIES, "value_priorities[]")
        for priority in priorities
    )
    if len(set(parsed_priorities)) != len(parsed_priorities):
        raise ValueError("`value_priorities` must not contain duplicates.")
    return {
        "value_priorities": parsed_priorities,
        "communication_style": _validate_choice(
            payload["communication_style"], COMMUNICATION_STYLES, "communication_style"
        ),
        "certainty_tendency": _validate_choice(
            payload["certainty_tendency"], CERTAINTY_TENDENCIES, "certainty_tendency"
        ),
        "openness_to_disagreement": _validate_choice(
            payload["openness_to_disagreement"], OPENNESS_LABELS, "openness_to_disagreement"
        ),
        "self_description": _validate_text(payload["self_description"], "self_description"),
    }


def _require_exact_keys(payload: dict[str, Any], required: set[str], name: str) -> None:
    if not isinstance(payload, dict):
        raise ValueError(f"{name} output must be an object.")
    keys = set(payload)
    missing = required - keys
    extra = keys - required
    if missing:
        raise ValueError(f"{name} output missing required fields: {sorted(missing)}.")
    if extra:
        raise ValueError(f"{name} output had unsupported fields: {sorted(extra)}.")


def _reject_numeric_fields(payload: dict[str, Any], name: str) -> None:
    if not isinstance(payload, dict):
        return
    numeric_fields = sorted(key for key in payload if "value" in key or "score" in key)
    if numeric_fields:
        raise ValueError(f"{name} output had agent-facing numeric fields: {numeric_fields}.")


def _validate_choice(value: Any, allowed: tuple[str, ...], field: str) -> str:
    if not isinstance(value, str) or value not in allowed:
        raise ValueError(f"`{field}` must be one of {allowed}.")
    return value


def _validate_text(value: Any, field: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"`{field}` must be a string.")
    text = " ".join(value.strip().split())
    if not text:
        raise ValueError(f"`{field}` must not be empty.")
    return text

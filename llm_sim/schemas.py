"""Structured output schemas and validators for LLM agent turns."""

from __future__ import annotations

from typing import Any

from .scale import LABEL_TO_VALUE, SCALE_VALUES, STANCE_LABELS, clamp_to_scale


PROMPT_SCHEMA_VERSION = "v1"


INITIALIZATION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["issue_stances"],
    "properties": {
        "issue_stances": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["issue_id", "stance_label", "stance_value"],
                "properties": {
                    "issue_id": {"type": "string"},
                    "stance_label": {"type": "string", "enum": list(STANCE_LABELS)},
                    "stance_value": {"type": "number", "minimum": -1.0, "maximum": 1.0},
                },
            },
        }
    },
}

EMITTER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["stance_label", "stance_value", "utterance"],
    "properties": {
        "stance_label": {"type": "string", "enum": list(STANCE_LABELS)},
        "stance_value": {"type": "number", "minimum": -1.0, "maximum": 1.0},
        "utterance": {"type": "string", "minLength": 1},
    },
}

RECEPTOR_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["updated_stance_value", "updated_trust_score", "reaction_summary"],
    "properties": {
        "updated_stance_value": {"type": "number", "minimum": -1.0, "maximum": 1.0},
        "updated_trust_score": {"type": "number", "minimum": -1.0, "maximum": 1.0},
        "reaction_summary": {"type": "string", "minLength": 1},
    },
}


def validate_emitter_output(payload: dict[str, Any]) -> dict[str, Any]:
    _require_exact_keys(payload, {"stance_label", "stance_value", "utterance"}, "emitter")
    label = _validate_label(payload["stance_label"], "stance_label")
    value = _validate_numeric_range(payload["stance_value"], "stance_value")
    clamped_value = clamp_to_scale(value)
    if LABEL_TO_VALUE[label] != clamped_value:
        raise ValueError("`stance_label` must match `stance_value` after scale clamping.")
    utterance = _validate_text(payload["utterance"], "utterance")
    return {
        "stance_label": label,
        "stance_value": clamped_value,
        "utterance": utterance,
    }


def validate_receptor_output(payload: dict[str, Any]) -> dict[str, Any]:
    _require_exact_keys(
        payload,
        {"updated_stance_value", "updated_trust_score", "reaction_summary"},
        "receptor",
    )
    return {
        "updated_stance_value": clamp_to_scale(
            _validate_numeric_range(payload["updated_stance_value"], "updated_stance_value")
        ),
        "updated_trust_score": clamp_to_scale(
            _validate_numeric_range(payload["updated_trust_score"], "updated_trust_score")
        ),
        "reaction_summary": _validate_text(payload["reaction_summary"], "reaction_summary"),
    }


def validate_initialization_output(
    payload: dict[str, Any],
    *,
    expected_issue_ids: list[str] | tuple[str, ...],
) -> dict[str, float]:
    _require_exact_keys(payload, {"issue_stances"}, "initialization")
    raw_stances = payload["issue_stances"]
    if not isinstance(raw_stances, list):
        raise ValueError("`issue_stances` must be a list.")

    expected = set(expected_issue_ids)
    parsed: dict[str, float] = {}
    for index, raw in enumerate(raw_stances):
        if not isinstance(raw, dict):
            raise ValueError(f"`issue_stances[{index}]` must be an object.")
        _require_exact_keys(raw, {"issue_id", "stance_label", "stance_value"}, "issue_stance")
        issue_id = _validate_text(raw["issue_id"], "issue_id")
        if issue_id not in expected:
            raise ValueError(f"unexpected issue_id {issue_id!r}.")
        if issue_id in parsed:
            raise ValueError(f"duplicate issue_id {issue_id!r}.")
        label = _validate_label(raw["stance_label"], "stance_label")
        value = clamp_to_scale(_validate_numeric_range(raw["stance_value"], "stance_value"))
        if LABEL_TO_VALUE[label] != value:
            raise ValueError("`stance_label` must match `stance_value` after scale clamping.")
        parsed[issue_id] = value

    if set(parsed) != expected:
        missing = ", ".join(sorted(expected - set(parsed)))
        raise ValueError(f"missing issue stances: {missing}.")
    return parsed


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


def _validate_label(value: Any, field: str) -> str:
    if not isinstance(value, str) or value not in STANCE_LABELS:
        raise ValueError(f"`{field}` must be one of {STANCE_LABELS}.")
    return value


def _validate_numeric_range(value: Any, field: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"`{field}` must be numeric.")
    numeric = float(value)
    if numeric < min(SCALE_VALUES) or numeric > max(SCALE_VALUES):
        raise ValueError(f"`{field}` must be within [-1, 1].")
    return numeric


def _validate_text(value: Any, field: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"`{field}` must be a string.")
    text = value.strip()
    if not text:
        raise ValueError(f"`{field}` must not be empty.")
    return text

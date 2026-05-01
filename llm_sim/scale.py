"""Shared stance and trust scale helpers for the LLM simulator."""

from __future__ import annotations

from typing import Final


STANCE_LABELS: Final[tuple[str, ...]] = (
    "strongly_disagree",
    "disagree",
    "neutral",
    "agree",
    "strongly_agree",
)
SCALE_VALUES: Final[tuple[float, ...]] = (-1.0, -0.5, 0.0, 0.5, 1.0)
LABEL_TO_VALUE: Final[dict[str, float]] = dict(zip(STANCE_LABELS, SCALE_VALUES))
VALUE_TO_LABEL: Final[dict[float, str]] = dict(zip(SCALE_VALUES, STANCE_LABELS))


def value_for_label(label: str) -> float:
    """Return the numeric scale value for a stance label."""

    try:
        return LABEL_TO_VALUE[label]
    except KeyError as exc:
        raise ValueError(f"unknown scale label: {label!r}") from exc


def label_for_value(value: float) -> str:
    """Return the canonical label for a scale value."""

    scaled = clamp_to_scale(value)
    return VALUE_TO_LABEL[scaled]


def clamp_to_scale(value: float) -> float:
    """Clamp a numeric value to the nearest fixed scale point."""

    numeric = float(value)
    return min(SCALE_VALUES, key=lambda candidate: abs(candidate - numeric))


def validate_scale_value(value: float, *, field: str = "value") -> float:
    """Validate that a value is exactly one of the fixed scale values."""

    numeric = float(value)
    if numeric not in SCALE_VALUES:
        raise ValueError(f"`{field}` must be one of {SCALE_VALUES}.")
    return numeric

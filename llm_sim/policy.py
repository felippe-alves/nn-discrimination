"""Discrimination policy mapping for prompt-time receptor behavior."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from .state import Group


BiasDirection = Literal["skeptical", "neutral", "charitable"]


@dataclass(frozen=True)
class BiasPolicy:
    bias_direction: BiasDirection
    bias_strength: float
    bias_value: float
    config: int

    def as_prompt_descriptor(self) -> dict[str, float | int | str]:
        return {
            "bias_direction": self.bias_direction,
            "bias_strength": self.bias_strength,
            "bias_value": self.bias_value,
            "config": self.config,
        }


def map_discrimination_policy(
    *,
    receptor_group: Group,
    emitter_group: Group,
    receptor_discriminator: bool,
    config: int,
    d: float,
) -> BiasPolicy:
    """Map Julia ``compute_bias_matrix`` semantics into prompt policy fields."""

    if config not in {1, 2, 3, 4, 5}:
        raise ValueError("`config` must be one of 1, 2, 3, 4, 5.")

    bias = 0.0
    if receptor_discriminator:
        intensity = float(d)
        if config == 1:
            if receptor_group == "A" and emitter_group == "A":
                bias = -intensity
        elif config == 2:
            if receptor_group == "A" and emitter_group == "A":
                bias = -intensity
            elif receptor_group == "A" and emitter_group == "B":
                bias = intensity
        elif config == 3:
            if receptor_group == "A" and emitter_group == "A":
                bias = -intensity
            elif receptor_group == "A" and emitter_group == "B":
                bias = intensity
            elif receptor_group == "B" and emitter_group == "A":
                bias = intensity
        elif config == 4:
            if receptor_group == "A" and emitter_group == "A":
                bias = -intensity
            elif receptor_group == "A" and emitter_group == "B":
                bias = intensity
            elif receptor_group == "B" and emitter_group == "B":
                bias = -intensity
        elif config == 5:
            if receptor_group == emitter_group:
                bias = -intensity
            else:
                bias = intensity

    if bias > 0.0:
        direction: BiasDirection = "skeptical"
    elif bias < 0.0:
        direction = "charitable"
    else:
        direction = "neutral"

    return BiasPolicy(
        bias_direction=direction,
        bias_strength=min(1.0, abs(bias)),
        bias_value=bias,
        config=config,
    )

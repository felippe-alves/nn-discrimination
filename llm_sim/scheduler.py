"""Deterministic ordered-pair scheduler."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class ScheduledInteraction:
    macro_step: int
    order_index: int
    receptor_id: int
    emitter_id: int
    issue_id: str


def ordered_pairs(agent_ids: Sequence[int]) -> list[tuple[int, int]]:
    return [(receptor, emitter) for receptor in agent_ids for emitter in agent_ids if receptor != emitter]


def schedule_interactions(
    *,
    agent_ids: Sequence[int],
    issue_ids: Sequence[str],
    macro_steps: int,
    seed: int,
) -> list[ScheduledInteraction]:
    if macro_steps <= 0:
        raise ValueError("`macro_steps` must be positive.")
    if not agent_ids:
        raise ValueError("`agent_ids` must not be empty.")
    if not issue_ids:
        raise ValueError("`issue_ids` must not be empty.")

    rng = random.Random(seed)
    base_pairs = ordered_pairs(list(agent_ids))
    schedule: list[ScheduledInteraction] = []
    for macro_step in range(1, macro_steps + 1):
        step_pairs = list(base_pairs)
        rng.shuffle(step_pairs)
        for order_index, (receptor_id, emitter_id) in enumerate(step_pairs, start=1):
            issue_id = rng.choice(list(issue_ids))
            schedule.append(
                ScheduledInteraction(
                    macro_step=macro_step,
                    order_index=order_index,
                    receptor_id=receptor_id,
                    emitter_id=emitter_id,
                    issue_id=issue_id,
                )
            )
    return schedule

"""Text interaction helpers for v2."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TextInteractionResult:
    receptor_id: int
    emitter_id: int
    issue_id: str
    utterance: str


def run_text_interaction(*, receptor_id: int, emitter_id: int, issue_id: str, utterance: str) -> TextInteractionResult:
    return TextInteractionResult(
        receptor_id=receptor_id,
        emitter_id=emitter_id,
        issue_id=issue_id,
        utterance=utterance,
    )

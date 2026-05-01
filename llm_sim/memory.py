"""Bounded memory summarization for prompt context."""

from __future__ import annotations

from collections.abc import Iterable

from .state import MemoryEntry


def summarize_memory(
    entries: Iterable[MemoryEntry],
    *,
    receptor_id: int | None = None,
    emitter_id: int | None = None,
    issue_id: str | None = None,
    max_entries: int = 4,
    max_chars: int = 700,
) -> str:
    """Return a compact newest-first summary suitable for prompt state blocks."""

    if max_entries <= 0:
        raise ValueError("`max_entries` must be positive.")
    if max_chars <= 0:
        raise ValueError("`max_chars` must be positive.")

    filtered = []
    for entry in entries:
        if receptor_id is not None and entry.receptor_id != receptor_id:
            continue
        if emitter_id is not None and entry.emitter_id != emitter_id:
            continue
        if issue_id is not None and entry.issue_id != issue_id:
            continue
        filtered.append(entry)

    if not filtered:
        return "No recent relevant interactions."

    parts = []
    for entry in sorted(filtered, key=lambda item: item.step, reverse=True)[:max_entries]:
        summary = " ".join(entry.summary.strip().split())
        if summary:
            parts.append(
                f"step={entry.step}; receptor={entry.receptor_id}; "
                f"emitter={entry.emitter_id}; issue={entry.issue_id}; summary={summary}"
            )
    if not parts:
        return "No recent relevant interactions."

    text = "\n".join(parts)
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3].rstrip() + "..."

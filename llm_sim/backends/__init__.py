"""Provider backend interfaces."""

from __future__ import annotations

from typing import Any, Protocol


class JSONBackend(Protocol):
    def complete_json(
        self,
        prompt: str,
        schema: dict[str, Any],
        seed: int,
        metadata: dict[str, Any],
    ) -> dict[str, Any]:
        ...

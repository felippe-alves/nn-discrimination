"""Replay recorder and loader for deterministic provider responses."""

from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from .providers.base import JSONProvider, ProviderError, validate_json_object


ReplayMode = Literal["off", "record", "replay"]

# Per-path write locks so concurrent threads recording to the same file don't interleave.
_path_locks: dict[str, threading.Lock] = {}
_path_locks_meta: threading.Lock = threading.Lock()


def _get_path_lock(path: Path) -> threading.Lock:
    key = str(path.resolve())
    with _path_locks_meta:
        if key not in _path_locks:
            _path_locks[key] = threading.Lock()
        return _path_locks[key]


@dataclass(frozen=True)
class ReplayKey:
    prompt_hash: str
    provider: str
    model: str
    seed: int
    agent_role: str
    interaction_context_hash: str

    @property
    def fixture_key(self) -> str:
        raw = "|".join(
            [
                self.prompt_hash,
                self.provider,
                self.model,
                str(self.seed),
                self.agent_role,
                self.interaction_context_hash,
            ]
        )
        return hashlib.sha1(raw.encode("utf-8")).hexdigest()

    def as_record(self) -> dict[str, Any]:
        return {
            "fixture_key": self.fixture_key,
            "prompt_hash": self.prompt_hash,
            "provider": self.provider,
            "model": self.model,
            "seed": self.seed,
            "agent_role": self.agent_role,
            "interaction_context_hash": self.interaction_context_hash,
        }


class ReplayStore:
    """JSONL-backed replay fixture store."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def build_key(
        self,
        *,
        prompt: str,
        provider: str,
        model: str,
        seed: int,
        metadata: dict[str, Any],
        system_prompt: str | None = None,
    ) -> ReplayKey:
        role = str(metadata.get("turn") or metadata.get("agent_role") or "unknown")
        context = _stable_json(
            {
                key: value
                for key, value in metadata.items()
                if key not in {"provider", "model", "fixture_key"}
            }
        )
        combined_prompt = prompt if system_prompt is None else f"[SYS]{system_prompt}\n[USR]{prompt}"
        return ReplayKey(
            prompt_hash=hash_text(combined_prompt),
            provider=provider,
            model=model,
            seed=seed,
            agent_role=role,
            interaction_context_hash=hash_text(context),
        )

    def load(self, key: ReplayKey, schema: dict[str, Any]) -> dict[str, Any]:
        for record in self._records():
            if record.get("fixture_key") == key.fixture_key:
                return validate_json_object(record.get("response"), schema)
        raise ProviderError(f"missing replay fixture {key.fixture_key}.")

    def append(self, key: ReplayKey, response: dict[str, Any], schema: dict[str, Any]) -> None:
        validated = validate_json_object(response, schema)
        record = key.as_record()
        record["response"] = validated
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with _get_path_lock(self.path):
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n")

    def _records(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        records: list[dict[str, Any]] = []
        with self.path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                text = line.strip()
                if not text:
                    continue
                try:
                    record = json.loads(text)
                except json.JSONDecodeError as exc:
                    raise ProviderError(f"invalid replay JSON at {self.path}:{line_number}.") from exc
                if not isinstance(record, dict):
                    raise ProviderError(f"replay record at {self.path}:{line_number} must be an object.")
                records.append(record)
        return records


class ReplayProvider(JSONProvider):
    """Thin replay/record adapter around any JSON provider."""

    def __init__(
        self,
        *,
        provider: JSONProvider | None,
        store: ReplayStore,
        mode: ReplayMode,
        provider_name: str | None = None,
        model: str | None = None,
    ) -> None:
        if mode not in {"off", "record", "replay"}:
            raise ValueError("replay mode must be one of off, record, replay.")
        if mode in {"off", "record"} and provider is None:
            raise ValueError(f"replay mode {mode!r} requires a live or fake provider.")
        self._provider = provider
        self._store = store
        self._mode = mode
        self.provider = provider_name or getattr(provider, "provider", "unknown")
        self.model = model or getattr(provider, "model", "unknown")

    def complete_json(
        self,
        prompt: str,
        schema: dict[str, Any],
        seed: int,
        metadata: dict[str, Any],
        *,
        system_prompt: str | None = None,
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        key = self._store.build_key(
            prompt=prompt,
            provider=self.provider,
            model=self.model,
            seed=seed,
            metadata=metadata,
            system_prompt=system_prompt,
        )
        if self._mode == "replay":
            return self._store.load(key, schema)

        assert self._provider is not None
        response = validate_json_object(
            self._provider.complete_json(prompt, schema, seed, metadata, system_prompt=system_prompt, max_tokens=max_tokens),
            schema,
        )
        if self._mode == "record":
            self._store.append(key, response, schema)
        return response


def hash_text(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def _stable_json(payload: dict[str, Any]) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)

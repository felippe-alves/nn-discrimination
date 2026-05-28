"""OpenAI-compatible JSON provider backend.

This module intentionally uses only the Python standard library so importing
the provider never requires live credentials or SDK installation.
"""

from __future__ import annotations

import json
import os
import threading
import time
import urllib.error
import urllib.request
from typing import Any

from llm_sim.env import load_dotenv

from .base import JSONProvider, ProviderError, validate_json_object


class OpenAICompatibleProvider(JSONProvider):
    """Call an OpenAI-compatible chat-completions endpoint."""

    _throttle_lock = threading.Lock()
    _last_request_at: dict[str, float] = {}
    _inflight_lock = threading.Lock()
    _inflight_limits: dict[str, int] = {}
    _inflight_semaphores: dict[str, threading.Semaphore] = {}

    def __init__(
        self,
        *,
        model: str,
        api_key: str | None = None,
        base_url: str | None = None,
        provider: str = "openai_compat",
        temperature: float = 0.0,
        max_tokens: int = 1024,
        timeout: float = 60.0,
        retry_attempts: int = 1,
        backoff_seconds: float = 0.0,
        rate_limit_backoff_seconds: float = 30.0,
        request_interval_seconds: float = 0.0,
        max_inflight_requests: int = 1,
        use_strict_schema: bool = True,
        use_json_object: bool = False,
    ) -> None:
        load_dotenv()
        self.provider = provider
        self.model = model
        self.api_key = (
            api_key
            if api_key is not None
            else os.environ.get("OPENAI_API_KEY") or os.environ.get("OPENROUTER_API_KEY")
        )
        self.base_url = (
            base_url
            if base_url is not None
            else (
                os.environ.get("OPENAI_BASE_URL")
                or os.environ.get("OPENROUTER_BASE_URL")
                or "https://api.openai.com/v1"
            )
        ).rstrip("/")
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.retry_attempts = max(1, int(retry_attempts))
        self.backoff_seconds = max(0.0, float(backoff_seconds))
        self.rate_limit_backoff_seconds = max(0.0, float(rate_limit_backoff_seconds))
        self.request_interval_seconds = max(0.0, float(request_interval_seconds))
        self.max_inflight_requests = max(1, int(max_inflight_requests))
        self.use_strict_schema = bool(use_strict_schema)
        self.use_json_object = bool(use_json_object)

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
        if not self.api_key:
            raise ProviderError(
                "OpenAI-compatible provider requires OPENAI_API_KEY, OPENROUTER_API_KEY, or api_key."
            )

        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        if self.use_json_object:
            response_format: dict[str, Any] = {"type": "json_object"}
        else:
            response_format = {
                "type": "json_schema",
                "json_schema": {
                    "name": str(metadata.get("turn", "llm_sim_response")),
                    "strict": self.use_strict_schema,
                    "schema": schema,
                },
            }
        body = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": max_tokens if max_tokens is not None else self.max_tokens,
            "seed": seed,
            "response_format": response_format,
        }
        last_error: Exception | None = None
        with self._inflight_slot():
            for attempt in range(1, self.retry_attempts + 1):
                self._throttle()
                request = urllib.request.Request(
                    f"{self.base_url}/chat/completions",
                    data=json.dumps(body).encode("utf-8"),
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json",
                    },
                    method="POST",
                )
                try:
                    with urllib.request.urlopen(request, timeout=self.timeout) as response:
                        response_body = response.read().decode("utf-8")
                    return validate_json_object(_extract_chat_json(response_body), schema)
                except urllib.error.HTTPError as exc:
                    detail = exc.read().decode("utf-8", errors="replace")
                    last_error = ProviderError(f"provider HTTP {exc.code}: {_truncate(detail)}")
                    if attempt >= self.retry_attempts or not _retryable_http_status(exc.code):
                        raise last_error from exc
                    self._sleep_before_retry(
                        attempt,
                        retry_after=exc.headers.get("Retry-After"),
                        rate_limited=exc.code == 429,
                    )
                except urllib.error.URLError as exc:
                    last_error = ProviderError(f"provider request failed: {exc.reason}")
                    if attempt >= self.retry_attempts:
                        raise last_error from exc
                    self._sleep_before_retry(attempt)
                except ProviderError as exc:
                    last_error = exc
                    if attempt >= self.retry_attempts:
                        raise
                    self._sleep_before_retry(attempt)

        raise ProviderError(str(last_error) if last_error else "provider request failed.")

    def _inflight_key(self) -> str:
        return f"{self.provider}:{self.base_url}:{self.model}"

    def _inflight_slot(self) -> "_SemaphoreSlot":
        key = self._inflight_key()
        with self._inflight_lock:
            current = self._inflight_limits.get(key)
            if current != self.max_inflight_requests:
                self._inflight_limits[key] = self.max_inflight_requests
                self._inflight_semaphores[key] = threading.Semaphore(self.max_inflight_requests)
            semaphore = self._inflight_semaphores[key]
        return _SemaphoreSlot(semaphore)

    def _throttle(self) -> None:
        if self.request_interval_seconds <= 0.0:
            return
        key = f"{self.provider}:{self.base_url}:{self.model}"
        with self._throttle_lock:
            now = time.monotonic()
            elapsed = now - self._last_request_at.get(key, 0.0)
            wait = self.request_interval_seconds - elapsed
            if wait > 0.0:
                time.sleep(wait)
            self._last_request_at[key] = time.monotonic()

    def _sleep_before_retry(
        self,
        attempt: int,
        *,
        retry_after: str | None = None,
        rate_limited: bool = False,
    ) -> None:
        delay = _retry_after_seconds(retry_after)
        if delay is None:
            base = self.rate_limit_backoff_seconds if rate_limited else self.backoff_seconds
            delay = base * (2 ** (attempt - 1))
        if delay > 0.0:
            time.sleep(delay)


def _extract_chat_json(response_body: str) -> dict[str, Any]:
    try:
        envelope = json.loads(response_body)
        content = envelope["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
        raise ProviderError("provider response did not match chat-completions shape.") from exc

    if isinstance(content, dict):
        payload = content
    else:
        text = _content_to_text(content)
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            extracted = _extract_first_json_object(text)
            if extracted is None:
                raise ProviderError(
                    f"provider message content was not valid JSON: {_truncate(text)}"
                ) from exc
            payload = extracted

    if not isinstance(payload, dict):
        raise ProviderError("provider JSON content must be an object.")
    return payload


def _content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                if isinstance(item.get("text"), str):
                    parts.append(item["text"])
                elif isinstance(item.get("content"), str):
                    parts.append(item["content"])
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts).strip()
    return str(content).strip()


def _extract_first_json_object(text: str) -> dict[str, Any] | None:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`").strip()
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:].strip()
    start = cleaned.find("{")
    if start < 0:
        return None
    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(cleaned)):
        char = cleaned[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                candidate = cleaned[start : index + 1]
                try:
                    payload = json.loads(candidate)
                except json.JSONDecodeError:
                    return None
                return payload if isinstance(payload, dict) else None
    return None


def _retryable_http_status(status: int) -> bool:
    return status == 429 or 500 <= status <= 599


def _retry_after_seconds(value: str | None) -> float | None:
    if value is None:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        return None


class _SemaphoreSlot:
    def __init__(self, semaphore: threading.Semaphore) -> None:
        self._semaphore = semaphore

    def __enter__(self) -> None:
        self._semaphore.acquire()
        return None

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._semaphore.release()
        return None


def _truncate(text: str, limit: int = 500) -> str:
    cleaned = " ".join(text.split())
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: limit - 3] + "..."

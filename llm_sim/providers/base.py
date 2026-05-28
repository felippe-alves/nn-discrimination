"""Provider adapter interface and JSON response validation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class ProviderError(RuntimeError):
    """Raised when a provider call or provider response is invalid."""


class JSONProvider(ABC):
    """Provider interface for structured JSON completions."""

    provider: str
    model: str

    @abstractmethod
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
        """Return a plain dict matching ``schema``.

        Implementations must not return provider-native wrapper objects.
        ``system_prompt``, when provided, is sent as the system role message before the user prompt.
        ``max_tokens``, when provided, overrides the provider-level default for this call only.
        """


def validate_json_object(payload: Any, schema: dict[str, Any]) -> dict[str, Any]:
    """Validate the JSON-schema subset used by the LLM simulator prompts."""

    _validate_value(payload, schema, "$")
    return dict(payload)


def _validate_value(value: Any, schema: dict[str, Any], path: str) -> None:
    schema_type = schema.get("type")
    if schema_type == "object":
        _validate_object(value, schema, path)
    elif schema_type == "array":
        if not isinstance(value, list):
            raise ProviderError(f"{path} must be an array.")
        if "minItems" in schema and len(value) < int(schema["minItems"]):
            raise ProviderError(f"{path} must have at least {schema['minItems']} items.")
        if "maxItems" in schema and len(value) > int(schema["maxItems"]):
            raise ProviderError(f"{path} must have at most {schema['maxItems']} items.")
        item_schema = schema.get("items", {})
        for index, item in enumerate(value):
            _validate_value(item, item_schema, f"{path}[{index}]")
    elif schema_type == "integer":
        if not isinstance(value, int) or isinstance(value, bool):
            raise ProviderError(f"{path} must be an integer.")
        if "minimum" in schema and value < int(schema["minimum"]):
            raise ProviderError(f"{path} must be >= {schema['minimum']}.")
        if "maximum" in schema and value > int(schema["maximum"]):
            raise ProviderError(f"{path} must be <= {schema['maximum']}.")
    elif schema_type == "string":
        if not isinstance(value, str):
            raise ProviderError(f"{path} must be a string.")
        if "minLength" in schema and len(value) < int(schema["minLength"]):
            raise ProviderError(f"{path} must have length at least {schema['minLength']}.")
        if "enum" in schema and value not in schema["enum"]:
            raise ProviderError(f"{path} must be one of {schema['enum']}.")
    elif schema_type == "number":
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise ProviderError(f"{path} must be numeric.")
        numeric = float(value)
        if "minimum" in schema and numeric < float(schema["minimum"]):
            raise ProviderError(f"{path} must be >= {schema['minimum']}.")
        if "maximum" in schema and numeric > float(schema["maximum"]):
            raise ProviderError(f"{path} must be <= {schema['maximum']}.")


def _validate_object(value: Any, schema: dict[str, Any], path: str) -> None:
    if not isinstance(value, dict):
        raise ProviderError(f"{path} must be an object.")

    required = set(schema.get("required", ()))
    keys = set(value)
    missing = required - keys
    if missing:
        raise ProviderError(f"{path} missing required fields: {sorted(missing)}.")

    properties = schema.get("properties", {})
    if schema.get("additionalProperties") is False:
        extra = keys - set(properties)
        if extra:
            raise ProviderError(f"{path} had unsupported fields: {sorted(extra)}.")

    for key, child_schema in properties.items():
        if key in value:
            _validate_value(value[key], child_schema, f"{path}.{key}")

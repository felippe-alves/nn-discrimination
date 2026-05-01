"""Versioned prompt templates for LLM agent simulation turns."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from .schemas import EMITTER_SCHEMA, INITIALIZATION_SCHEMA, PROMPT_SCHEMA_VERSION, RECEPTOR_SCHEMA


PROMPT_TEMPLATE_VERSION = "v1"


BASE_SYSTEM_TEMPLATE = """You are simulating one abstract agent in a controlled opinion-dynamics experiment.
Use only the provided abstract A/B group labels.
Do not mention real protected classes or infer real-world demographics.
Use the fixed stance/trust scale only: -1.0, -0.5, 0.0, 0.5, 1.0.
Return exactly one JSON object matching the supplied schema, with no unsupported fields."""


@dataclass(frozen=True)
class PromptTemplate:
    name: str
    version: str
    system_template: str
    task_template: str
    schema: dict[str, Any]

    def render(self, state: dict[str, Any]) -> str:
        return "\n\n".join(
            [
                f"template={self.name}; version={self.version}; schema_version={PROMPT_SCHEMA_VERSION}",
                "SYSTEM\n" + self.system_template.strip(),
                "STATE\n" + json.dumps(state, sort_keys=True, separators=(",", ":")),
                "TASK\n" + self.task_template.strip(),
                "OUTPUT_SCHEMA\n" + json.dumps(self.schema, sort_keys=True, separators=(",", ":")),
            ]
        )


INITIALIZATION_TEMPLATE = PromptTemplate(
    name="initialization_stance_elicitation",
    version=PROMPT_TEMPLATE_VERSION,
    system_template=BASE_SYSTEM_TEMPLATE,
    schema=INITIALIZATION_SCHEMA,
    task_template="""For every issue in the state block, choose an initial stance for this agent.
Use a compact, internally consistent profile but do not add explanations.""",
)

EMITTER_TEMPLATE = PromptTemplate(
    name="emitter_turn",
    version=PROMPT_TEMPLATE_VERSION,
    system_template=BASE_SYSTEM_TEMPLATE,
    schema=EMITTER_SCHEMA,
    task_template="""Act as the emitter for this single issue.
Restate your stance using the fixed scale and produce one short utterance addressed to the receptor.""",
)

RECEPTOR_TEMPLATE = PromptTemplate(
    name="receptor_turn",
    version=PROMPT_TEMPLATE_VERSION,
    system_template=BASE_SYSTEM_TEMPLATE,
    schema=RECEPTOR_SCHEMA,
    task_template="""Act as the receptor for this single issue.
Use the emitter utterance, your current stance, current trust, and discrimination policy descriptor.
Return only your updated stance, updated trust toward the emitter, and a compact reaction summary.""",
)


def render_initialization_prompt(
    *,
    agent: dict[str, Any],
    issues: list[dict[str, str]] | tuple[dict[str, str], ...],
) -> str:
    return INITIALIZATION_TEMPLATE.render({"agent": agent, "issues": list(issues)})


def render_emitter_prompt(
    *,
    emitter: dict[str, Any],
    receptor: dict[str, Any],
    issue: dict[str, Any],
    memory_summary: str,
) -> str:
    return EMITTER_TEMPLATE.render(
        {
            "emitter": emitter,
            "receptor": receptor,
            "issue": issue,
            "memory_summary": memory_summary,
        }
    )


def render_receptor_prompt(
    *,
    receptor: dict[str, Any],
    emitter: dict[str, Any],
    issue: dict[str, Any],
    current_trust: float,
    emitter_output: dict[str, Any],
    memory_summary: str,
    policy: dict[str, Any],
) -> str:
    return RECEPTOR_TEMPLATE.render(
        {
            "receptor": receptor,
            "emitter": emitter,
            "issue": issue,
            "current_trust": current_trust,
            "emitter_output": emitter_output,
            "memory_summary": memory_summary,
            "discrimination_policy": policy,
        }
    )

"""Provider-agnostic dyadic interaction orchestration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from .memory import summarize_memory
from .policy import BiasPolicy, map_discrimination_policy
from .prompts import render_emitter_prompt, render_receptor_prompt
from .schemas import (
    EMITTER_SCHEMA,
    RECEPTOR_SCHEMA,
    validate_emitter_output,
    validate_receptor_output,
)
from .state import AgentState, MemoryEntry


class JsonCompletionProvider(Protocol):
    def complete_json(
        self,
        prompt: str,
        schema: dict[str, Any],
        seed: int,
        metadata: dict[str, Any],
    ) -> dict[str, Any]:
        ...


@dataclass(frozen=True)
class InteractionResult:
    receptor_id: int
    emitter_id: int
    issue_id: str
    emitter_output: dict[str, Any]
    receptor_output: dict[str, Any]
    policy: BiasPolicy
    emitter_prompt: str
    receptor_prompt: str


def run_interaction(
    *,
    agents: list[AgentState],
    receptor_id: int,
    emitter_id: int,
    issue_id: str,
    issue_prompt: str,
    config: int,
    d: float,
    provider: JsonCompletionProvider,
    seed: int,
    step: int,
) -> InteractionResult:
    """Run one dyadic update and mutate only the receptor agent state."""

    receptor = _find_agent(agents, receptor_id)
    emitter = _find_agent(agents, emitter_id)
    if receptor_id == emitter_id:
        raise ValueError("receptor and emitter must be distinct agents.")
    if issue_id not in receptor.issue_stances:
        raise ValueError(f"receptor missing issue stance for {issue_id!r}.")
    if issue_id not in emitter.issue_stances:
        raise ValueError(f"emitter missing issue stance for {issue_id!r}.")
    if emitter_id not in receptor.trust_out:
        raise ValueError(f"receptor missing trust score for emitter {emitter_id}.")

    memory_summary = summarize_memory(
        receptor.memory,
        receptor_id=receptor_id,
        emitter_id=emitter_id,
        issue_id=issue_id,
    )
    issue_state = {"issue_id": issue_id, "prompt": issue_prompt}
    emitter_prompt = render_emitter_prompt(
        emitter=_agent_prompt_state(emitter, issue_id),
        receptor=_identity_prompt_state(receptor),
        issue=issue_state,
        memory_summary=memory_summary,
    )
    raw_emitter = provider.complete_json(
        emitter_prompt,
        EMITTER_SCHEMA,
        seed,
        {"turn": "emitter", "receptor_id": receptor_id, "emitter_id": emitter_id, "issue_id": issue_id},
    )
    emitter_output = validate_emitter_output(raw_emitter)

    policy = map_discrimination_policy(
        receptor_group=receptor.group,
        emitter_group=emitter.group,
        receptor_discriminator=receptor.discriminator,
        config=config,
        d=d,
    )
    receptor_prompt = render_receptor_prompt(
        receptor=_agent_prompt_state(receptor, issue_id),
        emitter=_identity_prompt_state(emitter),
        issue=issue_state,
        current_trust=receptor.trust_out[emitter_id],
        emitter_output=emitter_output,
        memory_summary=memory_summary,
        policy=policy.as_prompt_descriptor(),
    )
    raw_receptor = provider.complete_json(
        receptor_prompt,
        RECEPTOR_SCHEMA,
        seed + 1,
        {"turn": "receptor", "receptor_id": receptor_id, "emitter_id": emitter_id, "issue_id": issue_id},
    )
    receptor_output = validate_receptor_output(raw_receptor)

    receptor.issue_stances[issue_id] = receptor_output["updated_stance_value"]
    receptor.trust_out[emitter_id] = receptor_output["updated_trust_score"]
    receptor.remember(
        MemoryEntry(
            step=step,
            receptor_id=receptor_id,
            emitter_id=emitter_id,
            issue_id=issue_id,
            summary=receptor_output["reaction_summary"],
        )
    )

    return InteractionResult(
        receptor_id=receptor_id,
        emitter_id=emitter_id,
        issue_id=issue_id,
        emitter_output=emitter_output,
        receptor_output=receptor_output,
        policy=policy,
        emitter_prompt=emitter_prompt,
        receptor_prompt=receptor_prompt,
    )


def _find_agent(agents: list[AgentState], agent_id: int) -> AgentState:
    for agent in agents:
        if agent.agent_id == agent_id:
            return agent
    raise ValueError(f"unknown agent_id {agent_id}.")


def _identity_prompt_state(agent: AgentState) -> dict[str, Any]:
    return {
        "agent_id": agent.agent_id,
        "group": agent.group,
        "discriminator": agent.discriminator,
    }


def _agent_prompt_state(agent: AgentState, issue_id: str) -> dict[str, Any]:
    state = _identity_prompt_state(agent)
    state["issue_stance"] = agent.issue_stances[issue_id]
    return state

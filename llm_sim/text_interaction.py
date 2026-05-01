"""Provider-agnostic orchestration for text-native dyadic interactions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from .latent_model import LatentEvaluation, LatentUpdateResult, apply_latent_update
from .policy import BiasPolicy, map_discrimination_policy
from .text_prompts import render_text_emitter_prompt, render_text_receptor_prompt
from .text_schemas import (
    TEXT_EMITTER_SCHEMA,
    TEXT_RECEPTOR_SCHEMA,
    validate_text_emitter_output,
    validate_text_receptor_output,
)
from .text_state import DirectedTrustAttitude, IssueStanceNarrative, TextAgentState, TextMemoryEntry


class TextJsonCompletionProvider(Protocol):
    def complete_json(
        self,
        prompt: str,
        schema: dict[str, Any],
        seed: int,
        metadata: dict[str, Any],
    ) -> dict[str, Any]:
        ...


@dataclass(frozen=True)
class TextInteractionResult:
    receptor_id: int
    emitter_id: int
    issue_id: str
    emitter_output: dict[str, str]
    receptor_output: dict[str, str]
    policy: BiasPolicy
    latent_update: LatentUpdateResult
    emitter_prompt: str
    receptor_prompt: str


def run_text_interaction(
    *,
    agents: list[TextAgentState],
    receptor_id: int,
    emitter_id: int,
    issue_id: str,
    issue_prompt: str,
    config: int,
    d: float,
    provider: TextJsonCompletionProvider,
    seed: int,
    step: int,
) -> TextInteractionResult:
    """Run one text-native dyadic update and mutate only receptor text state."""

    receptor = _find_text_agent(agents, receptor_id)
    emitter = _find_text_agent(agents, emitter_id)
    if receptor_id == emitter_id:
        raise ValueError("receptor and emitter must be distinct agents.")
    if issue_id not in receptor.issue_stances:
        raise ValueError(f"receptor missing issue stance for {issue_id!r}.")
    if issue_id not in emitter.issue_stances:
        raise ValueError(f"emitter missing issue stance for {issue_id!r}.")
    if emitter_id not in receptor.trust_out:
        raise ValueError(f"receptor missing trust attitude for emitter {emitter_id}.")

    memory_summary = summarize_text_memory(
        receptor.memory,
        receptor_id=receptor_id,
        emitter_id=emitter_id,
        issue_id=issue_id,
    )
    issue_state = {"issue_id": issue_id, "prompt": issue_prompt}
    emitter_prompt = render_text_emitter_prompt(
        emitter=_text_agent_prompt_state(emitter, issue_id),
        receptor=_text_identity_prompt_state(receptor),
        issue=issue_state,
        memory_summary=memory_summary,
    )
    raw_emitter = provider.complete_json(
        emitter_prompt,
        TEXT_EMITTER_SCHEMA,
        seed,
        {"turn": "text_emitter", "receptor_id": receptor_id, "emitter_id": emitter_id, "issue_id": issue_id},
    )
    emitter_output = validate_text_emitter_output(raw_emitter)

    policy = map_discrimination_policy(
        receptor_group=receptor.group,
        emitter_group=emitter.group,
        receptor_discriminator=receptor.discriminator,
        config=config,
        d=d,
    )
    receptor_prompt = render_text_receptor_prompt(
        receptor=_text_agent_prompt_state(receptor, issue_id),
        emitter=_text_identity_prompt_state(emitter),
        issue=issue_state,
        current_trust_attitude=receptor.trust_out[emitter_id].to_dict(),
        emitter_output=emitter_output,
        memory_summary=memory_summary,
        policy_guidance=_textual_policy_guidance(policy),
    )
    raw_receptor = provider.complete_json(
        receptor_prompt,
        TEXT_RECEPTOR_SCHEMA,
        seed + 1,
        {"turn": "text_receptor", "receptor_id": receptor_id, "emitter_id": emitter_id, "issue_id": issue_id},
    )
    receptor_output = validate_text_receptor_output(raw_receptor)
    latent_update = apply_latent_update(
        receptor=receptor,
        emitter=emitter,
        issue_id=issue_id,
        evaluation=_latent_evaluation_from_output(receptor_output),
        policy=policy,
        step=step,
    )
    receptor.remember(
        TextMemoryEntry(
            step=step,
            receptor_id=receptor_id,
            emitter_id=emitter_id,
            issue_id=issue_id,
            summary=receptor_output["memory_summary"],
        )
    )

    return TextInteractionResult(
        receptor_id=receptor_id,
        emitter_id=emitter_id,
        issue_id=issue_id,
        emitter_output=emitter_output,
        receptor_output=receptor_output,
        policy=policy,
        latent_update=latent_update,
        emitter_prompt=emitter_prompt,
        receptor_prompt=receptor_prompt,
    )


def summarize_text_memory(
    entries: Any,
    *,
    receptor_id: int | None = None,
    emitter_id: int | None = None,
    issue_id: str | None = None,
    max_entries: int = 4,
    max_chars: int = 700,
) -> str:
    """Return a compact newest-first text memory summary for prompt context."""

    if max_entries <= 0:
        raise ValueError("`max_entries` must be positive.")
    if max_chars <= 0:
        raise ValueError("`max_chars` must be positive.")

    filtered: list[TextMemoryEntry] = []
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


def _find_text_agent(agents: list[TextAgentState], agent_id: int) -> TextAgentState:
    for agent in agents:
        if agent.agent_id == agent_id:
            return agent
    raise ValueError(f"unknown agent_id {agent_id}.")


def _text_identity_prompt_state(agent: TextAgentState) -> dict[str, Any]:
    return {
        "agent_id": agent.agent_id,
        "group": agent.group,
        "discriminator": agent.discriminator,
        "persona": agent.persona.to_dict(),
    }


def _text_agent_prompt_state(agent: TextAgentState, issue_id: str) -> dict[str, Any]:
    state = _text_identity_prompt_state(agent)
    state["issue_stance"] = agent.issue_stances[issue_id].to_dict()
    state["latent_traits"] = agent.latent_traits.to_dict()
    return state


def _textual_policy_guidance(policy: BiasPolicy) -> dict[str, str]:
    strength_label = _strength_label(policy.bias_strength)
    if policy.bias_direction == "skeptical":
        guidance = (
            "Move trust downward unless the emitter gives a particularly persuasive reason; "
            "stronger labels require more caution."
        )
    elif policy.bias_direction == "charitable":
        guidance = (
            "Move trust upward unless the emitter gives a particularly weak reason; "
            "stronger labels require more charity."
        )
    else:
        guidance = "Evaluate the emitter's claim without group-directed adjustment."
    return {
        "direction": policy.bias_direction,
        "strength": strength_label,
        "guidance": guidance,
    }


def _latent_evaluation_from_output(payload: dict[str, str]) -> LatentEvaluation:
    return LatentEvaluation(
        perceived_agreement=_map_scale(
            payload["perceived_agreement"],
            {
                "strongly_negative": -1.0,
                "negative": -0.5,
                "neutral": 0.0,
                "positive": 0.5,
                "strongly_positive": 1.0,
            },
        ),
        perceived_credibility=_map_scale(
            payload["perceived_credibility"],
            {"very_low": -1.0, "low": -0.5, "moderate": 0.0, "high": 0.5, "very_high": 1.0},
        ),
        perceived_cooperativeness=_map_scale(
            payload["perceived_cooperativeness"],
            {"hostile": -1.0, "guarded": -0.5, "neutral": 0.0, "cooperative": 0.5, "highly_cooperative": 1.0},
        ),
        perceived_in_group_alignment=_map_scale(
            payload["perceived_in_group_alignment"],
            {"strong_out_group": -1.0, "out_group": -0.5, "unclear": 0.0, "in_group": 0.5, "strong_in_group": 1.0},
        ),
        willingness_to_revise=_map_scale(
            payload["willingness_to_revise"],
            {"closed": -1.0, "resistant": -0.5, "considering": 0.0, "open": 0.5, "very_open": 1.0},
        ),
    )


def _map_scale(label: str, mapping: dict[str, float]) -> float:
    return float(mapping[label])


def _strength_label(strength: float) -> str:
    value = max(0.0, min(1.0, float(strength)))
    if value == 0.0:
        return "none"
    if value <= 0.25:
        return "weak"
    if value <= 0.5:
        return "moderate"
    if value <= 0.75:
        return "strong"
    return "extreme"

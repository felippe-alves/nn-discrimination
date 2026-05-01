"""Latent state dynamics for theory-facing text simulations."""

from __future__ import annotations

from dataclasses import dataclass

from .policy import BiasPolicy
from .text_state import (
    DirectedTrustAttitude,
    IssueStanceNarrative,
    LatentTraits,
    TextAgentState,
    label_for_latent_stance,
    label_for_latent_trust,
)


@dataclass(frozen=True)
class LatentEvaluation:
    perceived_agreement: float
    perceived_credibility: float
    perceived_cooperativeness: float
    perceived_in_group_alignment: float
    willingness_to_revise: float


@dataclass(frozen=True)
class LatentUpdateResult:
    stance_before: float
    stance_after: float
    trust_before: float
    trust_after: float
    stance_delta: float
    trust_delta: float


def apply_latent_update(
    *,
    receptor: TextAgentState,
    emitter: TextAgentState,
    issue_id: str,
    evaluation: LatentEvaluation,
    policy: BiasPolicy,
    step: int,
) -> LatentUpdateResult:
    stance_before = receptor.latent_issue_stances[issue_id]
    trust_before = receptor.latent_trust_out[emitter.agent_id]
    emitter_stance = emitter.latent_issue_stances[issue_id]

    group_alignment = 1.0 if receptor.group == emitter.group else -1.0
    bias_push = policy.bias_strength * group_alignment

    trust_signal = (
        0.45 * evaluation.perceived_credibility
        + 0.25 * evaluation.perceived_cooperativeness
        + 0.20 * evaluation.perceived_in_group_alignment
        + 0.10 * evaluation.perceived_agreement
    )
    trust_modulator = receptor.latent_traits.trust_plasticity
    trust_delta = trust_modulator * (trust_signal + bias_push) / 2.0
    trust_after = _clamp_scale(trust_before + trust_delta)

    receptivity = _stance_receptivity(
        receptor.latent_traits,
        trust_after=trust_after,
        policy=policy,
        evaluation=evaluation,
        same_group=receptor.group == emitter.group,
    )
    stance_target = evaluation.perceived_agreement * emitter_stance
    stance_delta = receptivity * (stance_target - stance_before)
    stance_after = _clamp_scale(stance_before + stance_delta)

    receptor.latent_trust_out[emitter.agent_id] = trust_after
    receptor.latent_issue_stances[issue_id] = stance_after
    receptor.trust_out[emitter.agent_id] = DirectedTrustAttitude(
        receptor_id=receptor.agent_id,
        emitter_id=emitter.agent_id,
        trust_attitude_label=label_for_latent_trust(trust_after),
        trust_rationale=(
            f"Updated from perceived credibility={evaluation.perceived_credibility:.2f}, "
            f"cooperativeness={evaluation.perceived_cooperativeness:.2f}, and policy={policy.bias_direction}."
        ),
        confidence_label=_confidence_label(abs(trust_delta)),
        last_updated_interaction=step,
    )
    receptor.issue_stances[issue_id] = IssueStanceNarrative(
        issue_id=issue_id,
        stance_label=label_for_latent_stance(stance_after),
        position_summary=_stance_summary(receptor, issue_id),
        rationale=(
            f"Updated from agreement={evaluation.perceived_agreement:.2f}, "
            f"willingness_to_revise={evaluation.willingness_to_revise:.2f}, and trust={trust_after:.2f}."
        ),
        confidence_label=_confidence_label(abs(stance_delta)),
        last_updated_interaction=step,
    )
    return LatentUpdateResult(
        stance_before=stance_before,
        stance_after=stance_after,
        trust_before=trust_before,
        trust_after=trust_after,
        stance_delta=stance_delta,
        trust_delta=trust_delta,
    )


def _stance_receptivity(
    traits: LatentTraits,
    *,
    trust_after: float,
    policy: BiasPolicy,
    evaluation: LatentEvaluation,
    same_group: bool,
) -> float:
    base = 0.10 + 0.55 * traits.reasoning_responsiveness
    flexibility = 1.0 - 0.65 * traits.conviction_rigidity
    trust_term = 0.20 + 0.35 * max(0.0, trust_after)
    revise_term = 0.40 + 0.60 * evaluation.willingness_to_revise
    group_term = 1.0 + (0.25 * traits.in_group_affinity if same_group else -0.25 * (1.0 - traits.out_group_openness))
    bias_term = 1.0 + (0.25 * policy.bias_strength if policy.bias_direction == "charitable" else -0.25 * policy.bias_strength if policy.bias_direction == "skeptical" else 0.0)
    return max(0.0, min(0.85, base * flexibility * trust_term * revise_term * group_term * bias_term))


def _stance_summary(agent: TextAgentState, issue_id: str) -> str:
    label = label_for_latent_stance(agent.latent_issue_stances[issue_id]).replace("_", " ")
    return (
        f"The {agent.latent_traits.archetype_label.replace('_', ' ')} now "
        f"{label} this issue in a {agent.latent_traits.expressive_style} way."
    )


def _confidence_label(magnitude: float) -> str:
    if magnitude >= 0.35:
        return "high"
    if magnitude >= 0.12:
        return "moderate"
    return "low"


def _clamp_scale(value: float) -> float:
    return max(-1.0, min(1.0, float(value)))

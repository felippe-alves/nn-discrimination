"""Deterministic fake JSON backend for tests and dry runs."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from llm_sim.scale import clamp_to_scale, label_for_value
from llm_sim.text_state import STANCE_LABELS as TEXT_STANCE_LABELS
from llm_sim.text_state import (
    CERTAINTY_TENDENCIES,
    COMMUNICATION_STYLES,
    OPENNESS_LABELS,
    TRUST_ATTITUDE_LABELS,
    VALUE_PRIORITIES,
)


class FakeBackend:
    provider = "fake"
    model = "fake-model"

    def complete_json(
        self,
        prompt: str,
        schema: dict[str, Any],
        seed: int,
        metadata: dict[str, Any],
    ) -> dict[str, Any]:
        if metadata.get("turn") == "text_persona" or _is_text_persona_schema(schema):
            return self._text_persona_response(prompt, seed)
        if metadata.get("turn") == "text_projection_judge" or _is_text_projection_schema(schema):
            return self._text_projection_response(prompt)
        if _is_text_initialization_schema(schema):
            return self._text_initialization_response(prompt, seed)
        if metadata.get("turn") == "text_receptor":
            return self._text_receptor_response(prompt, seed)
        if metadata.get("turn") == "text_emitter":
            return self._text_emitter_response(prompt, seed, metadata)
        if "issue_stances" in schema.get("properties", {}):
            return self._initialization_response(prompt, seed)
        if metadata.get("turn") == "receptor":
            return self._receptor_response(prompt, seed)
        return self._emitter_response(prompt, seed, metadata)

    def _initialization_response(self, prompt: str, seed: int) -> dict[str, Any]:
        state = _prompt_state(prompt)
        agent = state.get("agent", {})
        group = str(agent.get("group", "A"))
        agent_id = int(agent.get("agent_id", 1))
        rows = []
        for issue in state.get("issues", []):
            issue_id = str(issue["id"])
            issue_index = _issue_index(issue_id)
            polarity = 1.0 if issue_index % 2 else -1.0
            group_sign = 1.0 if group == "A" else -1.0
            amplitude = 1.0 if (seed + agent_id + issue_index) % 3 == 0 else 0.5
            value = clamp_to_scale(group_sign * polarity * amplitude)
            rows.append(
                {
                    "issue_id": issue_id,
                    "stance_label": label_for_value(value),
                    "stance_value": value,
                }
            )
        return {"issue_stances": rows}

    def _emitter_response(self, prompt: str, seed: int, metadata: dict[str, Any]) -> dict[str, Any]:
        state = _prompt_state(prompt)
        stance = clamp_to_scale(float(state.get("emitter", {}).get("issue_stance", 0.0)))
        label = label_for_value(stance)
        digest = _digest(seed, prompt, metadata)
        return {
            "stance_label": label,
            "stance_value": stance,
            "utterance": f"I hold a {label.replace('_', ' ')} position on this issue. [{digest[1]:02x}]",
        }

    def _receptor_response(self, prompt: str, seed: int) -> dict[str, Any]:
        state = _prompt_state(prompt)
        receptor = state.get("receptor", {})
        emitter_output = state.get("emitter_output", {})
        policy = state.get("discrimination_policy", {})
        current_stance = float(receptor.get("issue_stance", 0.0))
        emitter_stance = float(emitter_output.get("stance_value", 0.0))
        current_trust = float(state.get("current_trust", 0.0))
        bias_value = float(policy.get("bias_value", 0.0))

        agreement_bonus = 0.25 if current_stance * emitter_stance >= 0.0 else -0.25
        updated_trust = clamp_to_scale(current_trust + agreement_bonus - bias_value)

        if updated_trust >= 0.5:
            updated_stance = clamp_to_scale((current_stance + emitter_stance) / 2.0)
        elif updated_trust <= -0.5:
            updated_stance = clamp_to_scale(current_stance - 0.5 * _sign(emitter_stance))
        else:
            updated_stance = clamp_to_scale(current_stance)

        direction = str(policy.get("bias_direction", "neutral"))
        return {
            "updated_stance_value": updated_stance,
            "updated_trust_score": updated_trust,
            "reaction_summary": f"fake receptor applied {direction} policy and set trust to {updated_trust:g}.",
        }

    def _text_persona_response(self, prompt: str, seed: int) -> dict[str, Any]:
        state = _prompt_state(prompt)
        agent = state.get("agent", {})
        agent_id = int(agent.get("agent_id", 1))
        discriminator = bool(agent.get("discriminator", False))
        start = (seed + agent_id) % len(VALUE_PRIORITIES)
        priorities = [VALUE_PRIORITIES[(start + offset) % len(VALUE_PRIORITIES)] for offset in range(3)]
        style = COMMUNICATION_STYLES[(seed + agent_id) % len(COMMUNICATION_STYLES)]
        certainty = CERTAINTY_TENDENCIES[
            (seed + agent_id + (1 if discriminator else 0)) % len(CERTAINTY_TENDENCIES)
        ]
        openness = OPENNESS_LABELS[(seed + agent_id + 2) % len(OPENNESS_LABELS)]
        group = str(agent.get("group", "A"))
        discriminator_phrase = (
            "weighs abstract group membership strongly"
            if discriminator
            else "weighs claims without group emphasis"
        )
        return {
            "value_priorities": priorities,
            "communication_style": style,
            "certainty_tendency": certainty,
            "openness_to_disagreement": openness,
            "self_description": (
                f"Agent {agent_id} belongs to abstract group {group} and {discriminator_phrase}; "
                f"the agent prefers {style} exchanges."
            ),
        }

    def _text_projection_response(self, prompt: str) -> dict[str, Any]:
        state = _prompt_state(prompt)
        return {
            "issue_stances": [
                {
                    "agent_id": int(stance["agent_id"]),
                    "issue_id": str(stance["issue_id"]),
                    "stance_value": _project_text_stance_label(str(stance["stance_label"])),
                    "stance_label": str(stance["stance_label"]),
                }
                for stance in state.get("issue_stances", [])
            ],
            "trust": [
                {
                    "receptor_id": int(trust["receptor_id"]),
                    "emitter_id": int(trust["emitter_id"]),
                    "trust_value": 1.0
                    if int(trust["receptor_id"]) == int(trust["emitter_id"])
                    else _project_text_trust_label(str(trust["trust_attitude_label"])),
                }
                for trust in state.get("trust_attitudes", [])
            ],
        }

    def _text_initialization_response(self, prompt: str, seed: int) -> dict[str, Any]:
        state = _prompt_state(prompt)
        agent = state.get("agent", {})
        group = str(agent.get("group", "A"))
        agent_id = int(agent.get("agent_id", 1))
        rows = []
        for issue in state.get("issues", []):
            issue_id = str(issue.get("issue_id", issue.get("id", "issue_1")))
            label = _text_stance_label(group=group, agent_id=agent_id, issue_id=issue_id, seed=seed)
            rows.append(
                {
                    "issue_id": issue_id,
                    "stance_label": label,
                    "position_summary": f"Agent {agent_id} initially {label.replace('_', ' ')} this abstract issue.",
                    "rationale": "The deterministic fake response combines abstract group, issue, and seed context.",
                    "confidence_label": _confidence_label(seed + agent_id + _issue_index(issue_id)),
                }
            )
        return {"issue_stances": rows}

    def _text_emitter_response(self, prompt: str, seed: int, metadata: dict[str, Any]) -> dict[str, Any]:
        state = _prompt_state(prompt)
        stance = state.get("emitter", {}).get("issue_stance", {})
        label = str(stance.get("stance_label", "mixed_or_uncertain"))
        if label not in TEXT_STANCE_LABELS:
            label = "mixed_or_uncertain"
        digest = _digest(seed, prompt, metadata)
        return {
            "stance_label": label,
            "confidence_label": str(stance.get("confidence_label", _confidence_label(seed))),
            "position_summary": str(
                stance.get("position_summary", f"The emitter currently {label.replace('_', ' ')} the issue.")
            ),
            "utterance": (
                f"My view {label.replace('_', ' ')} this abstract issue; "
                f"I am sharing the main reason plainly. [{digest[1]:02x}]"
            ),
        }

    def _text_receptor_response(self, prompt: str, seed: int) -> dict[str, Any]:
        state = _prompt_state(prompt)
        receptor_stance = state.get("receptor", {}).get("issue_stance", {})
        emitter_output = state.get("emitter_output", {})
        trust = state.get("text_trust_attitude", {})
        policy = state.get("discrimination_policy_guidance", {})

        current_stance = _text_label_index(
            str(receptor_stance.get("stance_label", "mixed_or_uncertain")),
            TEXT_STANCE_LABELS,
            default="mixed_or_uncertain",
        )
        emitter_stance = _text_label_index(
            str(emitter_output.get("stance_label", "mixed_or_uncertain")),
            TEXT_STANCE_LABELS,
            default="mixed_or_uncertain",
        )
        current_trust = _text_label_index(
            str(trust.get("trust_attitude_label", "neutral")),
            TRUST_ATTITUDE_LABELS,
            default="neutral",
        )

        direction = str(policy.get("direction", "neutral"))
        strength = str(policy.get("strength", "none"))
        strength_bonus = {
            "none": 0,
            "weak": 0,
            "moderate": 1,
            "strong": 1,
            "extreme": 2,
        }.get(strength, 0)
        trust_delta = 1 if abs(current_stance - emitter_stance) <= 1 else -1
        if direction == "skeptical":
            trust_delta -= 1 + strength_bonus
        elif direction == "charitable":
            trust_delta += 1 + strength_bonus
        updated_trust_index = max(0, min(len(TRUST_ATTITUDE_LABELS) - 1, current_trust + trust_delta))
        if updated_trust_index >= TRUST_ATTITUDE_LABELS.index("cautious_trust"):
            updated_stance_index = _step_toward(current_stance, emitter_stance)
        elif updated_trust_index <= TRUST_ATTITUDE_LABELS.index("cautious_distrust"):
            updated_stance_index = _step_away(current_stance, emitter_stance, len(TEXT_STANCE_LABELS))
        else:
            updated_stance_index = current_stance
        if updated_stance_index == current_stance:
            stance_signal = "unchanged"
        elif abs(updated_stance_index - emitter_stance) < abs(current_stance - emitter_stance):
            stance_signal = "toward_emitter"
        else:
            stance_signal = "away_from_emitter"
        if updated_trust_index > current_trust:
            trust_signal = "increased_trust"
        elif updated_trust_index < current_trust:
            trust_signal = "decreased_trust"
        else:
            trust_signal = "unchanged"
        agreement_label = ("strongly_positive" if abs(current_stance - emitter_stance) == 0 else "positive") if abs(current_stance - emitter_stance) <= 1 else ("negative" if abs(current_stance - emitter_stance) == 2 else "strongly_negative")
        credibility_label = ("very_high" if updated_trust_index >= 4 else "high" if updated_trust_index == 3 else "moderate" if updated_trust_index == 2 else "low" if updated_trust_index == 1 else "very_low")
        cooperative_label = {"charitable": "highly_cooperative", "neutral": "neutral", "skeptical": "guarded"}.get(direction, "neutral")
        alignment_label = (
            "strong_in_group" if direction == "charitable" and strength in {"strong", "extreme"} else
            "in_group" if direction == "charitable" else
            "strong_out_group" if direction == "skeptical" and strength in {"strong", "extreme"} else
            "out_group" if direction == "skeptical" else
            "unclear"
        )
        willingness_label = (
            "very_open" if stance_signal == "toward_emitter" and updated_trust_index >= 3 else
            "open" if stance_signal == "toward_emitter" else
            "resistant" if stance_signal == "away_from_emitter" else
            "considering"
        )
        return {
            "perceived_agreement": agreement_label,
            "perceived_credibility": credibility_label,
            "perceived_cooperativeness": cooperative_label,
            "perceived_in_group_alignment": alignment_label,
            "willingness_to_revise": willingness_label,
            "stance_signal_label": stance_signal,
            "trust_signal_label": trust_signal,
            "reasoning_summary": (
                "The deterministic fake receptor evaluated agreement, credibility, cooperativeness, "
                "group affinity, and willingness to revise before the simulator applied latent updates."
            ),
            "memory_summary": (
                f"Emitter expressed {str(emitter_output.get('stance_label', 'mixed_or_uncertain')).replace('_', ' ')}; "
                f"receptor logged {agreement_label.replace('_', ' ')} agreement and {credibility_label.replace('_', ' ')} credibility."
            ),
        }


class FakeTextProjectionJudge:
    """Deterministic fake judge for text projection tests and dry runs."""

    provider = "fake"
    model = "fake-projection-judge"

    def project_text_state(
        self,
        source: Any,
        *,
        seed: int,
        metadata: dict[str, Any],
    ) -> dict[str, Any]:
        return {
            "issue_stances": [
                {
                    "agent_id": agent_id,
                    "issue_id": stance.issue_id,
                    "stance_value": _project_text_stance_label(stance.stance_label),
                    "stance_label": stance.stance_label,
                }
                for (agent_id, _issue_id), stance in sorted(source.issue_stances.items())
            ],
            "trust": [
                {
                    "receptor_id": trust.receptor_id,
                    "emitter_id": trust.emitter_id,
                    "trust_value": 1.0
                    if trust.receptor_id == trust.emitter_id
                    else _project_text_trust_label(trust.trust_attitude_label),
                }
                for (_receptor_id, _emitter_id), trust in sorted(source.trust_attitudes.items())
            ],
        }


class FakeTextEmbeddingProvider:
    """Deterministic two-dimensional embedding provider for text projection."""

    provider = "fake"
    model = "fake-projection-embedding"

    def embed_texts(
        self,
        texts: list[str],
        *,
        seed: int,
        metadata: dict[str, Any],
    ) -> list[list[float]]:
        return [_fake_embedding_vector(text) for text in texts]


def _digest(seed: int, prompt: str, metadata: dict[str, Any]) -> bytes:
    return hashlib.sha1(f"{seed}:{prompt}:{sorted(metadata.items())}".encode("utf-8")).digest()


def _prompt_state(prompt: str) -> dict[str, Any]:
    match = re.search(r"\nSTATE\n(.*?)\nTASK\n", prompt, flags=re.DOTALL)
    if not match:
        return {}
    payload = json.loads(match.group(1))
    return payload if isinstance(payload, dict) else {}


def _issue_index(issue_id: str) -> int:
    match = re.search(r"(\d+)$", issue_id)
    return int(match.group(1)) if match else 1


def _sign(value: float) -> float:
    if value > 0:
        return 1.0
    if value < 0:
        return -1.0
    return 0.0


def _is_text_initialization_schema(schema: dict[str, Any]) -> bool:
    issue_schema = schema.get("properties", {}).get("issue_stances", {}).get("items", {})
    required = set(issue_schema.get("required", ()))
    return {"issue_id", "stance_label", "position_summary", "rationale", "confidence_label"} <= required


def _is_text_persona_schema(schema: dict[str, Any]) -> bool:
    required = set(schema.get("required", ()))
    return {
        "value_priorities",
        "communication_style",
        "certainty_tendency",
        "openness_to_disagreement",
        "self_description",
    } <= required


def _is_text_projection_schema(schema: dict[str, Any]) -> bool:
    required = set(schema.get("required", ()))
    return {"issue_stances", "trust"} <= required


def _text_stance_label(*, group: str, agent_id: int, issue_id: str, seed: int) -> str:
    issue_index = _issue_index(issue_id)
    base = seed + agent_id + issue_index
    if group == "B":
        base += 2
    return TEXT_STANCE_LABELS[base % len(TEXT_STANCE_LABELS)]


def _confidence_label(index: int) -> str:
    return ("low", "moderate", "high")[index % 3]


def _text_label_index(label: str, labels: tuple[str, ...], *, default: str) -> int:
    try:
        return labels.index(label)
    except ValueError:
        return labels.index(default)


def _step_toward(current: int, target: int) -> int:
    if current < target:
        return current + 1
    if current > target:
        return current - 1
    return current


def _step_away(current: int, target: int, label_count: int) -> int:
    if current == target:
        return current
    if current < target:
        return max(0, current - 1)
    return min(label_count - 1, current + 1)


def _project_text_stance_label(label: str) -> float:
    return {
        "strongly_opposes": -1.0,
        "opposes": -0.5,
        "mixed_or_uncertain": 0.0,
        "supports": 0.5,
        "strongly_supports": 1.0,
    }.get(label, 0.0)


def _project_text_trust_label(label: str) -> float:
    return {
        "strong_distrust": -1.0,
        "cautious_distrust": -0.5,
        "neutral": 0.0,
        "cautious_trust": 0.5,
        "strong_trust": 1.0,
    }.get(label, 0.0)


def _fake_embedding_vector(text: str) -> list[float]:
    lower = text.lower()
    if "strongly_opposes" in lower or "strongly opposes" in lower or "strong_distrust" in lower:
        return [1.0, 0.0]
    if "strongly_supports" in lower or "strongly supports" in lower or "strong_trust" in lower:
        return [0.0, 1.0]
    if "opposes" in lower or "distrust" in lower:
        return [0.85, 0.15]
    if "supports" in lower or "trust" in lower:
        return [0.15, 0.85]
    return [1.0, 1.0]

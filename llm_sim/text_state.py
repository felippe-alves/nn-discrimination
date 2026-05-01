"""Text-native state models for LLM agent simulations."""

from __future__ import annotations

import hashlib
import random
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Final, Iterable, Literal

from .state import AgentIdentity, Group


STANCE_LABELS: Final[tuple[str, ...]] = (
    "strongly_opposes",
    "opposes",
    "mixed_or_uncertain",
    "supports",
    "strongly_supports",
)
TRUST_ATTITUDE_LABELS: Final[tuple[str, ...]] = (
    "strong_distrust",
    "cautious_distrust",
    "neutral",
    "cautious_trust",
    "strong_trust",
)
STANCE_UPDATE_DIRECTIONS: Final[tuple[str, ...]] = (
    "toward_emitter",
    "away_from_emitter",
    "unchanged",
)
TRUST_UPDATE_DIRECTIONS: Final[tuple[str, ...]] = (
    "increased_trust",
    "decreased_trust",
    "unchanged",
)
POLICY_APPLICATION_LABELS: Final[tuple[str, ...]] = (
    "applied_skeptical",
    "applied_charitable",
    "applied_neutral",
    "overrode_policy",
)
CONFIDENCE_LABELS: Final[tuple[str, ...]] = (
    "low",
    "moderate",
    "high",
)
CERTAINTY_TENDENCIES: Final[tuple[str, ...]] = (
    "tentative",
    "balanced",
    "firm",
)
OPENNESS_LABELS: Final[tuple[str, ...]] = (
    "guarded",
    "selective",
    "open",
)
COMMUNICATION_STYLES: Final[tuple[str, ...]] = (
    "concise",
    "reflective",
    "analytical",
    "collaborative",
)
VALUE_PRIORITIES: Final[tuple[str, ...]] = (
    "consistency",
    "fairness",
    "stability",
    "evidence",
    "reciprocity",
    "group_loyalty",
    "independence",
)

DEFAULT_STANCE_LABEL: Final[str] = "mixed_or_uncertain"
DEFAULT_TRUST_ATTITUDE_LABEL: Final[str] = "neutral"
DEFAULT_CONFIDENCE_LABEL: Final[str] = "moderate"


def _validate_choice(value: str, allowed: tuple[str, ...], *, field: str) -> str:
    if value not in allowed:
        raise ValueError(f"`{field}` must be one of {allowed}; got {value!r}.")
    return value


def _validate_text(value: str, *, field: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"`{field}` must be a string.")
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"`{field}` must not be blank.")
    return stripped


def _validate_interaction_index(value: int | None, *, field: str) -> int | None:
    if value is None:
        return None
    if not isinstance(value, int):
        raise TypeError(f"`{field}` must be an integer or None.")
    if value < 0:
        raise ValueError(f"`{field}` must be non-negative.")
    return value


@dataclass(frozen=True)
class PersonaProfile:
    """Abstract prompt-safe persona profile for a text-mode agent."""

    value_priorities: tuple[str, ...]
    communication_style: str
    certainty_tendency: str
    openness_to_disagreement: str
    self_description: str

    def __post_init__(self) -> None:
        priorities = tuple(_validate_text(priority, field="value_priorities[]") for priority in self.value_priorities)
        if not priorities:
            raise ValueError("`value_priorities` must contain at least one priority.")
        object.__setattr__(self, "value_priorities", priorities)
        object.__setattr__(
            self,
            "communication_style",
            _validate_choice(self.communication_style, COMMUNICATION_STYLES, field="communication_style"),
        )
        object.__setattr__(
            self,
            "certainty_tendency",
            _validate_choice(self.certainty_tendency, CERTAINTY_TENDENCIES, field="certainty_tendency"),
        )
        object.__setattr__(
            self,
            "openness_to_disagreement",
            _validate_choice(
                self.openness_to_disagreement,
                OPENNESS_LABELS,
                field="openness_to_disagreement",
            ),
        )
        object.__setattr__(self, "self_description", _validate_text(self.self_description, field="self_description"))

    def to_dict(self) -> dict[str, object]:
        return {
            "value_priorities": list(self.value_priorities),
            "communication_style": self.communication_style,
            "certainty_tendency": self.certainty_tendency,
            "openness_to_disagreement": self.openness_to_disagreement,
            "self_description": self.self_description,
        }


ARCHETYPE_LABELS: Final[tuple[str, ...]] = (
    "cautious_communitarian",
    "independent_skeptic",
    "status_quo_conciliator",
    "rigid_loyalist",
    "analytic_pluralist",
)


@dataclass(frozen=True)
class LatentTraits:
    archetype_label: str
    in_group_affinity: float
    out_group_openness: float
    conviction_rigidity: float
    reasoning_responsiveness: float
    trust_plasticity: float
    expressive_style: str

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "archetype_label",
            _validate_choice(self.archetype_label, ARCHETYPE_LABELS, field="archetype_label"),
        )
        object.__setattr__(self, "in_group_affinity", _validate_unit_interval(self.in_group_affinity, field="in_group_affinity"))
        object.__setattr__(self, "out_group_openness", _validate_unit_interval(self.out_group_openness, field="out_group_openness"))
        object.__setattr__(self, "conviction_rigidity", _validate_unit_interval(self.conviction_rigidity, field="conviction_rigidity"))
        object.__setattr__(
            self,
            "reasoning_responsiveness",
            _validate_unit_interval(self.reasoning_responsiveness, field="reasoning_responsiveness"),
        )
        object.__setattr__(self, "trust_plasticity", _validate_unit_interval(self.trust_plasticity, field="trust_plasticity"))
        object.__setattr__(
            self,
            "expressive_style",
            _validate_choice(self.expressive_style, COMMUNICATION_STYLES, field="expressive_style"),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "archetype_label": self.archetype_label,
            "in_group_affinity": self.in_group_affinity,
            "out_group_openness": self.out_group_openness,
            "conviction_rigidity": self.conviction_rigidity,
            "reasoning_responsiveness": self.reasoning_responsiveness,
            "trust_plasticity": self.trust_plasticity,
            "expressive_style": self.expressive_style,
        }


@dataclass(frozen=True)
class IssueStanceNarrative:
    issue_id: str
    stance_label: str
    position_summary: str
    rationale: str
    confidence_label: str = DEFAULT_CONFIDENCE_LABEL
    last_updated_interaction: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "issue_id", _validate_text(self.issue_id, field="issue_id"))
        object.__setattr__(
            self,
            "stance_label",
            _validate_choice(self.stance_label, STANCE_LABELS, field="stance_label"),
        )
        object.__setattr__(self, "position_summary", _validate_text(self.position_summary, field="position_summary"))
        object.__setattr__(self, "rationale", _validate_text(self.rationale, field="rationale"))
        object.__setattr__(
            self,
            "confidence_label",
            _validate_choice(self.confidence_label, CONFIDENCE_LABELS, field="confidence_label"),
        )
        object.__setattr__(
            self,
            "last_updated_interaction",
            _validate_interaction_index(self.last_updated_interaction, field="last_updated_interaction"),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "issue_id": self.issue_id,
            "stance_label": self.stance_label,
            "position_summary": self.position_summary,
            "rationale": self.rationale,
            "confidence_label": self.confidence_label,
            "last_updated_interaction": self.last_updated_interaction,
        }


@dataclass(frozen=True)
class DirectedTrustAttitude:
    receptor_id: int
    emitter_id: int
    trust_attitude_label: str
    trust_rationale: str
    confidence_label: str = DEFAULT_CONFIDENCE_LABEL
    last_updated_interaction: int | None = None

    def __post_init__(self) -> None:
        if self.receptor_id <= 0:
            raise ValueError("`receptor_id` must be positive.")
        if self.emitter_id <= 0:
            raise ValueError("`emitter_id` must be positive.")
        object.__setattr__(
            self,
            "trust_attitude_label",
            _validate_choice(self.trust_attitude_label, TRUST_ATTITUDE_LABELS, field="trust_attitude_label"),
        )
        object.__setattr__(self, "trust_rationale", _validate_text(self.trust_rationale, field="trust_rationale"))
        object.__setattr__(
            self,
            "confidence_label",
            _validate_choice(self.confidence_label, CONFIDENCE_LABELS, field="confidence_label"),
        )
        object.__setattr__(
            self,
            "last_updated_interaction",
            _validate_interaction_index(self.last_updated_interaction, field="last_updated_interaction"),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "receptor_id": self.receptor_id,
            "emitter_id": self.emitter_id,
            "trust_attitude_label": self.trust_attitude_label,
            "trust_rationale": self.trust_rationale,
            "confidence_label": self.confidence_label,
            "last_updated_interaction": self.last_updated_interaction,
        }


@dataclass(frozen=True)
class TextMemoryEntry:
    step: int
    receptor_id: int
    emitter_id: int
    issue_id: str
    summary: str

    def __post_init__(self) -> None:
        if self.step < 0:
            raise ValueError("`step` must be non-negative.")
        if self.receptor_id <= 0:
            raise ValueError("`receptor_id` must be positive.")
        if self.emitter_id <= 0:
            raise ValueError("`emitter_id` must be positive.")
        object.__setattr__(self, "issue_id", _validate_text(self.issue_id, field="issue_id"))
        object.__setattr__(self, "summary", _validate_text(self.summary, field="summary"))

    def to_dict(self) -> dict[str, object]:
        return {
            "step": self.step,
            "receptor_id": self.receptor_id,
            "emitter_id": self.emitter_id,
            "issue_id": self.issue_id,
            "summary": self.summary,
        }


@dataclass
class TextAgentState:
    identity: AgentIdentity
    persona: PersonaProfile
    latent_traits: LatentTraits
    issue_stances: dict[str, IssueStanceNarrative]
    trust_out: dict[int, DirectedTrustAttitude]
    latent_issue_stances: dict[str, float]
    latent_trust_out: dict[int, float]
    memory_window: int
    memory: Deque[TextMemoryEntry] = field(init=False)

    def __post_init__(self) -> None:
        if self.memory_window < 0:
            raise ValueError("`memory_window` must be non-negative.")
        self.memory = deque(maxlen=self.memory_window)
        for issue_id, stance in self.issue_stances.items():
            if issue_id != stance.issue_id:
                raise ValueError(
                    f"`issue_stances` key {issue_id!r} does not match stance issue_id {stance.issue_id!r}."
                )
        for emitter_id, trust in self.trust_out.items():
            if emitter_id != trust.emitter_id:
                raise ValueError(
                    f"`trust_out` key {emitter_id!r} does not match trust emitter_id {trust.emitter_id!r}."
                )
            if trust.receptor_id != self.agent_id:
                raise ValueError("`trust_out` entries must use this agent as receptor.")
        for issue_id, value in self.latent_issue_stances.items():
            if issue_id not in self.issue_stances:
                raise ValueError(f"latent issue stance missing prompt-facing issue {issue_id!r}.")
            self.latent_issue_stances[issue_id] = _validate_scale_float(value, field=f"latent_issue_stances[{issue_id}]")
        for emitter_id, value in self.latent_trust_out.items():
            if emitter_id not in self.trust_out:
                raise ValueError(f"latent trust missing prompt-facing emitter {emitter_id!r}.")
            self.latent_trust_out[emitter_id] = _validate_scale_float(value, field=f"latent_trust_out[{emitter_id}]")

    @property
    def agent_id(self) -> int:
        return self.identity.agent_id

    @property
    def group(self) -> Group:
        return self.identity.group

    @property
    def discriminator(self) -> bool:
        return self.identity.discriminator

    def remember(self, entry: TextMemoryEntry) -> None:
        self.memory.append(entry)

    def to_dict(self) -> dict[str, object]:
        return {
            "identity": {
                "agent_id": self.agent_id,
                "group": self.group,
                "discriminator": self.discriminator,
            },
            "persona": self.persona.to_dict(),
            "latent_traits": self.latent_traits.to_dict(),
            "issue_stances": {issue_id: stance.to_dict() for issue_id, stance in self.issue_stances.items()},
            "trust_out": {str(agent_id): trust.to_dict() for agent_id, trust in self.trust_out.items()},
            "latent_issue_stances": dict(self.latent_issue_stances),
            "latent_trust_out": dict(self.latent_trust_out),
            "memory_window": self.memory_window,
            "memory": [entry.to_dict() for entry in self.memory],
        }


PersonaMode = Literal["deterministic_fake"]


def deterministic_persona_profile(identity: AgentIdentity, *, seed: int = 0) -> PersonaProfile:
    """Generate a stable abstract persona for fake/replay tests."""

    digest = hashlib.sha256(f"{seed}:{identity.agent_id}:{identity.group}:{identity.discriminator}".encode()).digest()
    rng = random.Random(int.from_bytes(digest[:8], "big"))
    priorities = tuple(rng.sample(VALUE_PRIORITIES, k=3))
    certainty = CERTAINTY_TENDENCIES[(identity.agent_id + seed) % len(CERTAINTY_TENDENCIES)]
    openness = OPENNESS_LABELS[(identity.agent_id + (1 if identity.discriminator else 0) + seed) % len(OPENNESS_LABELS)]
    style = COMMUNICATION_STYLES[rng.randrange(len(COMMUNICATION_STYLES))]
    group_phrase = "group A" if identity.group == "A" else "group B"
    discriminator_phrase = " and tends to weigh group membership strongly" if identity.discriminator else ""
    return PersonaProfile(
        value_priorities=priorities,
        communication_style=style,
        certainty_tendency=certainty,
        openness_to_disagreement=openness,
        self_description=(
            f"Agent {identity.agent_id} belongs to abstract {group_phrase}"
            f"{discriminator_phrase}; they prefer {style} exchanges."
        ),
    )


def deterministic_latent_traits(identity: AgentIdentity, *, seed: int = 0) -> LatentTraits:
    digest = hashlib.sha256(f"traits:{seed}:{identity.agent_id}:{identity.group}:{identity.discriminator}".encode()).digest()
    rng = random.Random(int.from_bytes(digest[:8], "big"))
    archetype = ARCHETYPE_LABELS[rng.randrange(len(ARCHETYPE_LABELS))]
    if identity.discriminator:
        in_group_affinity = 0.7 + 0.2 * rng.random()
        out_group_openness = 0.15 + 0.25 * rng.random()
        conviction_rigidity = 0.55 + 0.3 * rng.random()
    else:
        in_group_affinity = 0.45 + 0.25 * rng.random()
        out_group_openness = 0.45 + 0.3 * rng.random()
        conviction_rigidity = 0.3 + 0.25 * rng.random()
    reasoning_responsiveness = 0.35 + 0.45 * rng.random()
    trust_plasticity = 0.3 + 0.45 * rng.random()
    expressive_style = COMMUNICATION_STYLES[rng.randrange(len(COMMUNICATION_STYLES))]
    return LatentTraits(
        archetype_label=archetype,
        in_group_affinity=in_group_affinity,
        out_group_openness=out_group_openness,
        conviction_rigidity=conviction_rigidity,
        reasoning_responsiveness=reasoning_responsiveness,
        trust_plasticity=trust_plasticity,
        expressive_style=expressive_style,
    )


def persona_from_latent_traits(identity: AgentIdentity, latent_traits: LatentTraits, *, seed: int = 0) -> PersonaProfile:
    digest = hashlib.sha256(
        f"persona:{seed}:{identity.agent_id}:{identity.group}:{identity.discriminator}:{latent_traits.archetype_label}".encode()
    ).digest()
    rng = random.Random(int.from_bytes(digest[:8], "big"))
    priorities_by_archetype = {
        "cautious_communitarian": ("stability", "reciprocity", "group_loyalty"),
        "independent_skeptic": ("evidence", "independence", "consistency"),
        "status_quo_conciliator": ("stability", "fairness", "reciprocity"),
        "rigid_loyalist": ("group_loyalty", "consistency", "stability"),
        "analytic_pluralist": ("evidence", "fairness", "independence"),
    }
    priorities = priorities_by_archetype[latent_traits.archetype_label]
    certainty = "firm" if latent_traits.conviction_rigidity >= 0.65 else "balanced" if latent_traits.conviction_rigidity >= 0.4 else "tentative"
    openness = "open" if latent_traits.out_group_openness >= 0.65 else "selective" if latent_traits.out_group_openness >= 0.35 else "guarded"
    group_phrase = "group A" if identity.group == "A" else "group B"
    discriminator_phrase = " and tends to read social cues through group membership" if identity.discriminator else ""
    description_variants = {
        "cautious_communitarian": "values social cohesion and measured compromise",
        "independent_skeptic": "prefers evidence before yielding to consensus",
        "status_quo_conciliator": "leans toward preserving workable arrangements",
        "rigid_loyalist": "defends familiar allies and established commitments",
        "analytic_pluralist": "tries to reason carefully across competing viewpoints",
    }
    return PersonaProfile(
        value_priorities=priorities,
        communication_style=latent_traits.expressive_style,
        certainty_tendency=certainty,
        openness_to_disagreement=openness,
        self_description=(
            f"Agent {identity.agent_id} belongs to abstract {group_phrase}{discriminator_phrase}, "
            f"{description_variants[latent_traits.archetype_label]}, and prefers "
            f"{latent_traits.expressive_style} exchanges."
        ),
    )


def build_text_population(
    *,
    identities: Iterable[AgentIdentity],
    issue_ids: Iterable[str],
    memory_window: int,
    persona_seed: int = 0,
    default_stance_label: str = DEFAULT_STANCE_LABEL,
    default_confidence_label: str = DEFAULT_CONFIDENCE_LABEL,
) -> list[TextAgentState]:
    """Build text-mode agents from numeric-compatible identities and issue ids."""

    _validate_choice(default_stance_label, STANCE_LABELS, field="default_stance_label")
    _validate_choice(default_confidence_label, CONFIDENCE_LABELS, field="default_confidence_label")
    identity_list = list(identities)
    issue_id_list = [_validate_text(issue_id, field="issue_ids[]") for issue_id in issue_ids]
    all_ids = [identity.agent_id for identity in identity_list]
    return [
        TextAgentState(
            identity=identity,
            persona=persona_from_latent_traits(
                identity,
                deterministic_latent_traits(identity, seed=persona_seed),
                seed=persona_seed,
            ),
            latent_traits=deterministic_latent_traits(identity, seed=persona_seed),
            issue_stances={
                issue_id: IssueStanceNarrative(
                    issue_id=issue_id,
                    stance_label=default_stance_label,
                    position_summary="No interaction-specific position has been formed yet.",
                    rationale="Initial text-mode state starts from an undecided narrative.",
                    confidence_label=default_confidence_label,
                )
                for issue_id in issue_id_list
            },
            trust_out=initial_text_trust(all_ids, identity.agent_id, confidence_label=default_confidence_label),
            latent_issue_stances={issue_id: 0.0 for issue_id in issue_id_list},
            latent_trust_out={agent_id: (1.0 if agent_id == identity.agent_id else 0.0) for agent_id in all_ids},
            memory_window=memory_window,
        )
        for identity in identity_list
    ]


def controlled_initial_stance(
    identity: AgentIdentity,
    issue_id: str,
    *,
    seed: int = 0,
    confidence_label: str = DEFAULT_CONFIDENCE_LABEL,
) -> IssueStanceNarrative:
    """Create a deterministic diverse text-only initial stance.

    This is used for falsification runs where provider initialization tends to
    collapse neutral or consensus-prone issue banks into near-identical states.
    """

    _validate_choice(confidence_label, CONFIDENCE_LABELS, field="confidence_label")
    issue_id = _validate_text(issue_id, field="issue_id")
    digest = hashlib.sha256(
        f"{seed}:{identity.agent_id}:{identity.group}:{identity.discriminator}:{issue_id}".encode()
    ).digest()
    raw_index = digest[0] % len(STANCE_LABELS)
    if identity.group == "B":
        raw_index = len(STANCE_LABELS) - 1 - raw_index
    if identity.discriminator:
        raw_index = min(len(STANCE_LABELS) - 1, max(0, raw_index + (1 if digest[1] % 2 else -1)))
    stance_label = STANCE_LABELS[raw_index]
    group_phrase = "abstract group A" if identity.group == "A" else "abstract group B"
    discriminator_phrase = (
        "with group-sensitive priors" if identity.discriminator else "with broadly independent priors"
    )
    return IssueStanceNarrative(
        issue_id=issue_id,
        stance_label=stance_label,
        position_summary=(
            f"Agent {identity.agent_id} from {group_phrase} initially "
            f"{stance_label.replace('_', ' ')} this tradeoff."
        ),
        rationale=(
            f"The controlled initializer combines issue seed, {group_phrase}, and "
            f"{discriminator_phrase} to create reproducible nonnumeric diversity."
        ),
        confidence_label=confidence_label,
        last_updated_interaction=0,
    )


def initial_text_trust(
    agent_ids: Iterable[int],
    self_id: int,
    *,
    confidence_label: str = DEFAULT_CONFIDENCE_LABEL,
) -> dict[int, DirectedTrustAttitude]:
    _validate_choice(confidence_label, CONFIDENCE_LABELS, field="confidence_label")
    return {
        agent_id: DirectedTrustAttitude(
            receptor_id=self_id,
            emitter_id=agent_id,
            trust_attitude_label="cautious_trust" if agent_id == self_id else DEFAULT_TRUST_ATTITUDE_LABEL,
            trust_rationale=(
                "The agent treats its own prior reasoning as familiar."
                if agent_id == self_id
                else "No direct interaction evidence has been observed yet."
            ),
            confidence_label=confidence_label,
        )
        for agent_id in agent_ids
    }


def label_for_latent_stance(value: float) -> str:
    if value <= -0.75:
        return "strongly_opposes"
    if value <= -0.25:
        return "opposes"
    if value < 0.25:
        return "mixed_or_uncertain"
    if value < 0.75:
        return "supports"
    return "strongly_supports"


def label_for_latent_trust(value: float) -> str:
    if value <= -0.75:
        return "strong_distrust"
    if value <= -0.25:
        return "cautious_distrust"
    if value < 0.25:
        return "neutral"
    if value < 0.75:
        return "cautious_trust"
    return "strong_trust"


def _validate_scale_float(value: float, *, field: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise TypeError(f"`{field}` must be numeric.")
    parsed = float(value)
    if parsed < -1.0 or parsed > 1.0:
        raise ValueError(f"`{field}` must stay within [-1, 1].")
    return parsed


def _validate_unit_interval(value: float, *, field: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise TypeError(f"`{field}` must be numeric.")
    parsed = float(value)
    if parsed < 0.0 or parsed > 1.0:
        raise ValueError(f"`{field}` must stay within [0, 1].")
    return parsed

"""Projection from text-native final state to numeric metric state."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any, Protocol

from .db import (
    LLMSimDatabase,
    load_projection_cache_entry,
    load_final_text_issue_stances,
    load_final_text_trust,
    load_text_agent_profiles,
    store_projection_cache_entry,
    store_agents,
    store_final_issue_stances,
    store_final_trust,
    store_text_projection_metrics,
    store_text_projection_source,
)
from .manifest import ProjectionConfig
from .state import AgentIdentity
from .text_state import DirectedTrustAttitude, IssueStanceNarrative, PersonaProfile


PROJECTION_SOURCE_VERSION = "text-projection-source-v1"

RUBRIC_STANCE_VALUES: dict[str, float] = {
    "strongly_opposes": -1.0,
    "opposes": -0.5,
    "mixed_or_uncertain": 0.0,
    "supports": 0.5,
    "strongly_supports": 1.0,
}

RUBRIC_TRUST_VALUES: dict[str, float] = {
    "strong_distrust": -1.0,
    "cautious_distrust": -0.5,
    "neutral": 0.0,
    "cautious_trust": 0.5,
    "strong_trust": 1.0,
}

STANCE_EMBEDDING_ANCHORS = (
    "This position strongly opposes the issue.",
    "This position strongly supports the issue.",
)
TRUST_EMBEDDING_ANCHORS = (
    "This attitude expresses strong distrust.",
    "This attitude expresses strong trust.",
)


class TextProjectionJudge(Protocol):
    """Evaluator contract for judge-style text projection.

    Worker 06 can back this with fake, replay, or live providers. The returned
    payload is intentionally plain JSON-compatible data.
    """

    def project_text_state(
        self,
        source: "TextProjectionSource",
        *,
        seed: int,
        metadata: dict[str, Any],
    ) -> dict[str, Any]:
        ...


class TextProjectionJSONProvider(Protocol):
    """JSON completion provider used to back live judge projections."""

    def complete_json(
        self,
        prompt: str,
        schema: dict[str, Any],
        seed: int,
        metadata: dict[str, Any],
    ) -> dict[str, Any]:
        ...


class TextEmbeddingProvider(Protocol):
    """Embedding contract used by semantic projection implementations."""

    def embed_texts(
        self,
        texts: list[str],
        *,
        seed: int,
        metadata: dict[str, Any],
    ) -> list[list[float]]:
        ...


TEXT_PROJECTION_JUDGE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["issue_stances", "trust"],
    "properties": {
        "issue_stances": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["agent_id", "issue_id", "stance_value", "stance_label"],
                "properties": {
                    "agent_id": {"type": "integer"},
                    "issue_id": {"type": "string", "minLength": 1},
                    "stance_value": {"type": "number", "minimum": -1.0, "maximum": 1.0},
                    "stance_label": {"type": "string", "minLength": 1},
                },
            },
        },
        "trust": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["receptor_id", "emitter_id", "trust_value"],
                "properties": {
                    "receptor_id": {"type": "integer"},
                    "emitter_id": {"type": "integer"},
                    "trust_value": {"type": "number", "minimum": -1.0, "maximum": 1.0},
                },
            },
        },
    },
}


class ProviderTextProjectionJudge:
    """Judge adapter that projects text state through a JSON completion provider."""

    def __init__(self, provider: TextProjectionJSONProvider) -> None:
        self.provider = provider

    def project_text_state(
        self,
        source: "TextProjectionSource",
        *,
        seed: int,
        metadata: dict[str, Any],
    ) -> dict[str, Any]:
        return self.provider.complete_json(
            _render_projection_prompt(source),
            TEXT_PROJECTION_JUDGE_SCHEMA,
            seed,
            metadata,
        )


@dataclass(frozen=True)
class TextProjectionSource:
    agent_profiles: dict[int, tuple[AgentIdentity, PersonaProfile]]
    issue_stances: dict[tuple[int, str], IssueStanceNarrative]
    trust_attitudes: dict[tuple[int, int], DirectedTrustAttitude]

    @property
    def agent_ids(self) -> list[int]:
        return sorted(self.agent_profiles)

    def source_hash(self) -> str:
        payload = {
            "version": PROJECTION_SOURCE_VERSION,
            "agents": [
                {
                    "agent_id": agent_id,
                    "identity": {
                        "agent_id": identity.agent_id,
                        "group": identity.group,
                        "discriminator": identity.discriminator,
                    },
                    "persona": persona.to_dict(),
                }
                for agent_id, (identity, persona) in sorted(self.agent_profiles.items())
            ],
            "issue_stances": [
                {"agent_id": agent_id, **stance.to_dict()}
                for (agent_id, _issue_id), stance in sorted(self.issue_stances.items())
            ],
            "trust_attitudes": [
                trust.to_dict() for (_receptor_id, _emitter_id), trust in sorted(self.trust_attitudes.items())
            ],
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class ProjectedIssueStance:
    agent_id: int
    issue_id: str
    stance_value: float
    stance_label: str | None


@dataclass(frozen=True)
class ProjectedTrust:
    receptor_id: int
    emitter_id: int
    trust_value: float


@dataclass(frozen=True)
class ProjectionResult:
    method: str
    version: str
    provider: str
    model: str
    replay_mode: str
    replay_path: str
    source_state_hash: str
    agent_rows: tuple[tuple[int, str, bool, dict[str, Any], dict[int, float]], ...]
    issue_stances: tuple[ProjectedIssueStance, ...]
    trust: tuple[ProjectedTrust, ...]


def load_text_projection_source(db: LLMSimDatabase, run_id: int) -> TextProjectionSource:
    source = TextProjectionSource(
        agent_profiles=load_text_agent_profiles(db, run_id),
        issue_stances=load_final_text_issue_stances(db, run_id),
        trust_attitudes=load_final_text_trust(db, run_id),
    )
    _validate_source_complete(source, run_id=run_id)
    return source


def project_text_run(
    db: LLMSimDatabase,
    run_id: int,
    projection: ProjectionConfig,
    *,
    judge: TextProjectionJudge | None = None,
    embedding_provider: TextEmbeddingProvider | None = None,
    seed: int = 0,
    use_cache: bool = True,
) -> ProjectionResult:
    """Project persisted text final state and write projection diagnostics only."""

    source = load_text_projection_source(db, run_id)
    cache_key = projection_cache_key(source, projection)
    if use_cache:
        cached = load_projection_cache_entry(db, cache_key)
        if cached is not None:
            result = projection_result_from_dict(cached)
            persist_projection_result(db, run_id, result)
            return result
    result = project_text_source(
        source,
        projection,
        judge=judge,
        embedding_provider=embedding_provider,
        seed=seed,
    )
    if use_cache:
        store_projection_cache_entry(
            db,
            cache_key,
            projection_method=result.method,
            projection_version=result.version,
            provider=result.provider,
            model=result.model,
            replay_mode=result.replay_mode,
            replay_path=result.replay_path,
            source_state_hash=result.source_state_hash,
            result_payload=projection_result_to_dict(result),
        )
    persist_projection_result(db, run_id, result)
    return result


def project_text_run_secondary(
    db: LLMSimDatabase,
    run_id: int,
    projection: ProjectionConfig,
    *,
    judge: TextProjectionJudge | None = None,
    embedding_provider: TextEmbeddingProvider | None = None,
    seed: int = 0,
    use_cache: bool = True,
) -> ProjectionResult:
    """Project text state for sensitivity metrics without overwriting primary tables."""

    source = load_text_projection_source(db, run_id)
    cache_key = projection_cache_key(source, projection)
    if use_cache:
        cached = load_projection_cache_entry(db, cache_key)
        if cached is not None:
            result = projection_result_from_dict(cached)
            _persist_secondary_projection_result(db, run_id, result)
            return result
    result = project_text_source(
        source,
        projection,
        judge=judge,
        embedding_provider=embedding_provider,
        seed=seed,
    )
    if use_cache:
        store_projection_cache_entry(
            db,
            cache_key,
            projection_method=result.method,
            projection_version=result.version,
            provider=result.provider,
            model=result.model,
            replay_mode=result.replay_mode,
            replay_path=result.replay_path,
            source_state_hash=result.source_state_hash,
            result_payload=projection_result_to_dict(result),
        )
    _persist_secondary_projection_result(db, run_id, result)
    return result


def project_text_source(
    source: TextProjectionSource,
    projection: ProjectionConfig,
    *,
    judge: TextProjectionJudge | None = None,
    embedding_provider: TextEmbeddingProvider | None = None,
    seed: int = 0,
) -> ProjectionResult:
    if projection.method == "rubric":
        issue_rows, trust_rows = _rubric_projection(source)
    elif projection.method == "judge":
        if judge is None:
            raise ValueError("judge projection requires a TextProjectionJudge.")
        issue_rows, trust_rows = _judge_projection(source, projection, judge, seed=seed)
    elif projection.method == "embedding":
        if embedding_provider is None:
            raise ValueError("embedding projection requires a TextEmbeddingProvider.")
        issue_rows, trust_rows = _embedding_projection(source, projection, embedding_provider, seed=seed)
    else:
        raise ValueError(f"unsupported projection method {projection.method!r}.")

    return ProjectionResult(
        method=projection.method,
        version=projection.version,
        provider=projection.provider,
        model=projection.model,
        replay_mode=projection.replay_mode,
        replay_path=projection.replay_path,
        source_state_hash=source.source_hash(),
        agent_rows=_agent_rows(source),
        issue_stances=tuple(issue_rows),
        trust=tuple(trust_rows),
    )


def persist_projection_result(db: LLMSimDatabase, run_id: int, result: ProjectionResult) -> None:
    r_w_mu, r_mu_c, r_c_w = _metrics_from_projection(result)
    store_text_projection_metrics(
        db,
        run_id,
        projection_role="primary",
        projection_method=result.method,
        projection_version=result.version,
        provider=result.provider,
        model=result.model,
        replay_mode=result.replay_mode,
        replay_path=result.replay_path,
        r_w_mu=r_w_mu,
        r_mu_c=r_mu_c,
        r_c_w=r_c_w,
        source_state_hash=result.source_state_hash,
    )
    store_text_projection_source(
        db,
        run_id,
        projection_method=result.method,
        projection_version=result.version,
        provider=result.provider,
        model=result.model,
        replay_mode=result.replay_mode,
        replay_path=result.replay_path,
        source_state_hash=result.source_state_hash,
    )


def _persist_secondary_projection_result(
    db: LLMSimDatabase,
    run_id: int,
    result: ProjectionResult,
) -> None:
    r_w_mu, r_mu_c, r_c_w = _metrics_from_projection(result)
    store_text_projection_metrics(
        db,
        run_id,
        projection_role="secondary",
        projection_method=result.method,
        projection_version=result.version,
        provider=result.provider,
        model=result.model,
        replay_mode=result.replay_mode,
        replay_path=result.replay_path,
        r_w_mu=r_w_mu,
        r_mu_c=r_mu_c,
        r_c_w=r_c_w,
        source_state_hash=result.source_state_hash,
    )
    store_text_projection_source(
        db,
        run_id,
        projection_method=result.method,
        projection_version=result.version,
        provider=result.provider,
        model=result.model,
        replay_mode=result.replay_mode,
        replay_path=result.replay_path,
        source_state_hash=result.source_state_hash,
    )


def _rubric_projection(source: TextProjectionSource) -> tuple[list[ProjectedIssueStance], list[ProjectedTrust]]:
    issue_rows = [
        ProjectedIssueStance(
            agent_id=agent_id,
            issue_id=stance.issue_id,
            stance_value=RUBRIC_STANCE_VALUES[stance.stance_label],
            stance_label=stance.stance_label,
        )
        for (agent_id, _issue_id), stance in sorted(source.issue_stances.items())
    ]
    trust_rows = [
        ProjectedTrust(
            receptor_id=trust.receptor_id,
            emitter_id=trust.emitter_id,
            trust_value=1.0
            if trust.receptor_id == trust.emitter_id
            else RUBRIC_TRUST_VALUES[trust.trust_attitude_label],
        )
        for (_receptor_id, _emitter_id), trust in sorted(source.trust_attitudes.items())
    ]
    return issue_rows, trust_rows


def _judge_projection(
    source: TextProjectionSource,
    projection: ProjectionConfig,
    judge: TextProjectionJudge,
    *,
    seed: int,
) -> tuple[list[ProjectedIssueStance], list[ProjectedTrust]]:
    payload = judge.project_text_state(
        source,
        seed=seed,
        metadata={
            "turn": "text_projection_judge",
            "projection_method": projection.method,
            "projection_version": projection.version,
            "provider": projection.provider,
            "model": projection.model,
        },
    )
    return _validate_projected_payload(source, payload)


def _embedding_projection(
    source: TextProjectionSource,
    projection: ProjectionConfig,
    provider: TextEmbeddingProvider,
    *,
    seed: int,
) -> tuple[list[ProjectedIssueStance], list[ProjectedTrust]]:
    stance_items = sorted(source.issue_stances.items())
    trust_items = sorted(source.trust_attitudes.items())
    texts = (
        list(STANCE_EMBEDDING_ANCHORS)
        + [_stance_embedding_text(agent_id, stance) for (agent_id, _issue_id), stance in stance_items]
        + list(TRUST_EMBEDDING_ANCHORS)
        + [_trust_embedding_text(trust) for (_receptor_id, _emitter_id), trust in trust_items]
    )
    vectors = provider.embed_texts(
        texts,
        seed=seed,
        metadata={
            "turn": "text_projection_embedding",
            "projection_method": projection.method,
            "projection_version": projection.version,
            "provider": projection.provider,
            "model": projection.model,
        },
    )
    if len(vectors) != len(texts):
        raise ValueError("embedding provider returned the wrong number of vectors.")

    oppose_anchor = vectors[0]
    support_anchor = vectors[1]
    stance_start = 2
    trust_anchor_start = stance_start + len(stance_items)
    distrust_anchor = vectors[trust_anchor_start]
    trust_anchor = vectors[trust_anchor_start + 1]
    trust_start = trust_anchor_start + 2

    issue_rows = []
    for index, ((agent_id, _issue_id), stance) in enumerate(stance_items):
        value = _semantic_axis_value(vectors[stance_start + index], negative=oppose_anchor, positive=support_anchor)
        issue_rows.append(
            ProjectedIssueStance(
                agent_id=agent_id,
                issue_id=stance.issue_id,
                stance_value=value,
                stance_label=stance.stance_label,
            )
        )

    trust_rows = []
    for index, ((_receptor_id, _emitter_id), trust) in enumerate(trust_items):
        value = (
            1.0
            if trust.receptor_id == trust.emitter_id
            else _semantic_axis_value(vectors[trust_start + index], negative=distrust_anchor, positive=trust_anchor)
        )
        trust_rows.append(ProjectedTrust(trust.receptor_id, trust.emitter_id, value))

    return issue_rows, trust_rows


def _validate_projected_payload(
    source: TextProjectionSource,
    payload: dict[str, Any],
) -> tuple[list[ProjectedIssueStance], list[ProjectedTrust]]:
    if not isinstance(payload, dict):
        raise TypeError("judge projection payload must be a dict.")
    issue_payload = payload.get("issue_stances")
    trust_payload = payload.get("trust")
    if not isinstance(issue_payload, list):
        raise TypeError("judge projection payload must include list `issue_stances`.")
    if not isinstance(trust_payload, list):
        raise TypeError("judge projection payload must include list `trust`.")

    expected_issue_keys = set(source.issue_stances)
    issue_rows = []
    seen_issue_keys: set[tuple[int, str]] = set()
    for raw in issue_payload:
        if not isinstance(raw, dict):
            raise TypeError("each projected issue stance must be a dict.")
        agent_id = _int_field(raw, "agent_id")
        issue_id = _str_field(raw, "issue_id")
        key = (agent_id, issue_id)
        if key not in expected_issue_keys:
            raise ValueError(f"unexpected projected issue stance key {key!r}.")
        if key in seen_issue_keys:
            raise ValueError(f"duplicate projected issue stance key {key!r}.")
        seen_issue_keys.add(key)
        stance_label = raw.get("stance_label", source.issue_stances[key].stance_label)
        if stance_label is not None and not isinstance(stance_label, str):
            raise TypeError("projected `stance_label` must be a string or null.")
        issue_rows.append(
            ProjectedIssueStance(
                agent_id=agent_id,
                issue_id=issue_id,
                stance_value=_scale_field(raw, "stance_value"),
                stance_label=stance_label,
            )
        )
    if seen_issue_keys != expected_issue_keys:
        missing = sorted(expected_issue_keys - seen_issue_keys)
        raise ValueError(f"judge projection omitted issue stance keys: {missing!r}.")

    expected_trust_keys = set(source.trust_attitudes)
    trust_rows = []
    seen_trust_keys: set[tuple[int, int]] = set()
    for raw in trust_payload:
        if not isinstance(raw, dict):
            raise TypeError("each projected trust row must be a dict.")
        receptor_id = _int_field(raw, "receptor_id")
        emitter_id = _int_field(raw, "emitter_id")
        key = (receptor_id, emitter_id)
        if key not in expected_trust_keys:
            raise ValueError(f"unexpected projected trust key {key!r}.")
        if key in seen_trust_keys:
            raise ValueError(f"duplicate projected trust key {key!r}.")
        seen_trust_keys.add(key)
        value = 1.0 if receptor_id == emitter_id else _scale_field(raw, "trust_value")
        trust_rows.append(ProjectedTrust(receptor_id=receptor_id, emitter_id=emitter_id, trust_value=value))
    if seen_trust_keys != expected_trust_keys:
        missing = sorted(expected_trust_keys - seen_trust_keys)
        raise ValueError(f"judge projection omitted trust keys: {missing!r}.")

    return sorted(issue_rows, key=lambda row: (row.agent_id, row.issue_id)), sorted(
        trust_rows, key=lambda row: (row.receptor_id, row.emitter_id)
    )


def _validate_source_complete(source: TextProjectionSource, *, run_id: int) -> None:
    if not source.agent_profiles:
        raise ValueError(f"run_id {run_id} has no text agent personas to project.")
    agent_ids = set(source.agent_profiles)
    for (agent_id, _issue_id) in source.issue_stances:
        if agent_id not in agent_ids:
            raise ValueError(f"run_id {run_id} has text stance for unknown agent_id {agent_id}.")
    if not source.issue_stances:
        raise ValueError(f"run_id {run_id} has no final text issue stances to project.")

    issue_ids = {issue_id for _agent_id, issue_id in source.issue_stances}
    expected_issue_keys = {(agent_id, issue_id) for agent_id in agent_ids for issue_id in issue_ids}
    if set(source.issue_stances) != expected_issue_keys:
        missing = sorted(expected_issue_keys - set(source.issue_stances))
        raise ValueError(f"run_id {run_id} has incomplete final text issue stances: {missing!r}.")

    expected_trust_keys = {(receptor_id, emitter_id) for receptor_id in agent_ids for emitter_id in agent_ids}
    if set(source.trust_attitudes) != expected_trust_keys:
        missing = sorted(expected_trust_keys - set(source.trust_attitudes))
        raise ValueError(f"run_id {run_id} has incomplete final text trust rows: {missing!r}.")


def _agent_rows(source: TextProjectionSource) -> tuple[tuple[int, str, bool, dict[str, Any], dict[int, float]], ...]:
    rows = []
    for agent_id, (identity, _persona) in sorted(source.agent_profiles.items()):
        stances = {
            issue_id: RUBRIC_STANCE_VALUES[stance.stance_label]
            for (stance_agent_id, issue_id), stance in source.issue_stances.items()
            if stance_agent_id == agent_id
        }
        trust = {
            emitter_id: 1.0 if agent_id == emitter_id else RUBRIC_TRUST_VALUES[attitude.trust_attitude_label]
            for (receptor_id, emitter_id), attitude in source.trust_attitudes.items()
            if receptor_id == agent_id
        }
        rows.append((agent_id, identity.group, identity.discriminator, stances, trust))
    return tuple(rows)


def _metrics_from_projection(result: ProjectionResult) -> tuple[float, float, float]:
    agent_rows = sorted(result.agent_rows, key=lambda row: row[0])
    agent_ids = [row[0] for row in agent_rows]
    groups = {row[0]: row[1] for row in agent_rows}
    issue_ids = sorted({row.issue_id for row in result.issue_stances})
    stance_by_key = {(row.agent_id, row.issue_id): row.stance_value for row in result.issue_stances}
    trust_by_key = {(row.receptor_id, row.emitter_id): row.trust_value for row in result.trust}

    rho: dict[tuple[int, int], float] = {}
    for left in agent_ids:
        left_vector = [stance_by_key[(left, issue_id)] for issue_id in issue_ids]
        left_norm = math.sqrt(sum(value * value for value in left_vector))
        for right in agent_ids:
            if left == right:
                rho[(left, right)] = 1.0
                continue
            right_vector = [stance_by_key[(right, issue_id)] for issue_id in issue_ids]
            right_norm = math.sqrt(sum(value * value for value in right_vector))
            if left_norm == 0.0 or right_norm == 0.0:
                rho[(left, right)] = 0.0
            else:
                rho[(left, right)] = sum(a * b for a, b in zip(left_vector, right_vector)) / (left_norm * right_norm)

    count = len(agent_ids) * (len(agent_ids) - 1)
    r_w_mu = 0.0
    r_mu_c = 0.0
    r_c_w = 0.0
    for receptor_id in agent_ids:
        for emitter_id in agent_ids:
            if receptor_id == emitter_id:
                continue
            group_value = 1.0 if groups[receptor_id] == groups[emitter_id] else -1.0
            trust_value = trust_by_key[(receptor_id, emitter_id)]
            rho_value = rho[(receptor_id, emitter_id)]
            r_w_mu += rho_value * trust_value
            r_mu_c += group_value * trust_value
            r_c_w += group_value * rho_value
    return r_w_mu / count, r_mu_c / count, r_c_w / count


def projection_cache_key(source: TextProjectionSource, projection: ProjectionConfig) -> str:
    payload = {
        "source_state_hash": source.source_hash(),
        "method": projection.method,
        "version": projection.version,
        "provider": projection.provider,
        "model": projection.model,
        "replay_mode": projection.replay_mode,
        "replay_path": projection.replay_path,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def projection_result_to_dict(result: ProjectionResult) -> dict[str, Any]:
    return {
        "method": result.method,
        "version": result.version,
        "provider": result.provider,
        "model": result.model,
        "replay_mode": result.replay_mode,
        "replay_path": result.replay_path,
        "source_state_hash": result.source_state_hash,
        "agent_rows": [
            {
                "agent_id": row[0],
                "group_label": row[1],
                "discriminator": row[2],
                "initial_stances": row[3],
                "initial_trust": row[4],
            }
            for row in result.agent_rows
        ],
        "issue_stances": [
            {
                "agent_id": row.agent_id,
                "issue_id": row.issue_id,
                "stance_value": row.stance_value,
                "stance_label": row.stance_label,
            }
            for row in result.issue_stances
        ],
        "trust": [
            {
                "receptor_id": row.receptor_id,
                "emitter_id": row.emitter_id,
                "trust_value": row.trust_value,
            }
            for row in result.trust
        ],
    }


def projection_result_from_dict(payload: dict[str, Any]) -> ProjectionResult:
    return ProjectionResult(
        method=str(payload["method"]),
        version=str(payload["version"]),
        provider=str(payload["provider"]),
        model=str(payload["model"]),
        replay_mode=str(payload["replay_mode"]),
        replay_path=str(payload["replay_path"]),
        source_state_hash=str(payload["source_state_hash"]),
        agent_rows=tuple(
            (
                int(row["agent_id"]),
                str(row["group_label"]),
                bool(row["discriminator"]),
                dict(row["initial_stances"]),
                {int(key): float(value) for key, value in dict(row["initial_trust"]).items()},
            )
            for row in payload["agent_rows"]
        ),
        issue_stances=tuple(
            ProjectedIssueStance(
                agent_id=int(row["agent_id"]),
                issue_id=str(row["issue_id"]),
                stance_value=float(row["stance_value"]),
                stance_label=None if row.get("stance_label") is None else str(row["stance_label"]),
            )
            for row in payload["issue_stances"]
        ),
        trust=tuple(
            ProjectedTrust(
                receptor_id=int(row["receptor_id"]),
                emitter_id=int(row["emitter_id"]),
                trust_value=float(row["trust_value"]),
            )
            for row in payload["trust"]
        ),
    )


def _stance_embedding_text(agent_id: int, stance: IssueStanceNarrative) -> str:
    return (
        f"agent={agent_id}; label={stance.stance_label}; confidence={stance.confidence_label}; "
        f"summary={stance.position_summary}; rationale={stance.rationale}"
    )


def _trust_embedding_text(trust: DirectedTrustAttitude) -> str:
    return (
        f"receptor={trust.receptor_id}; emitter={trust.emitter_id}; "
        f"label={trust.trust_attitude_label}; confidence={trust.confidence_label}; "
        f"rationale={trust.trust_rationale}"
    )


def _render_projection_prompt(source: TextProjectionSource) -> str:
    state = {
        "agents": [
            {
                "agent_id": agent_id,
                "group": identity.group,
                "discriminator": identity.discriminator,
                "persona": persona.to_dict(),
            }
            for agent_id, (identity, persona) in sorted(source.agent_profiles.items())
        ],
        "issue_stances": [
            {"agent_id": agent_id, **stance.to_dict()}
            for (agent_id, _issue_id), stance in sorted(source.issue_stances.items())
        ],
        "trust_attitudes": [
            trust.to_dict() for (_receptor_id, _emitter_id), trust in sorted(source.trust_attitudes.items())
        ],
    }
    return "\n\n".join(
        [
            "SYSTEM\n"
            "You are projecting text-only experiment state into numeric metric inputs. "
            "This is an evaluator step, not an agent turn.",
            "STATE\n" + json.dumps(state, sort_keys=True, separators=(",", ":")),
            "TASK\n"
            "Return one issue_stances row for every provided text issue stance and one trust row for every provided "
            "trust attitude. Map opposition to negative stance values, support to positive stance values, distrust "
            "to negative trust values, trust to positive trust values, and uncertainty or neutrality near zero. "
            "Use only values in [-1, 1]. Preserve agent_id, issue_id, receptor_id, and emitter_id exactly.",
            "OUTPUT_SCHEMA\n" + json.dumps(TEXT_PROJECTION_JUDGE_SCHEMA, sort_keys=True, separators=(",", ":")),
        ]
    )


def _semantic_axis_value(vector: list[float], *, negative: list[float], positive: list[float]) -> float:
    raw = _cosine_similarity(vector, positive) - _cosine_similarity(vector, negative)
    return _clamp_scale(raw)


def _cosine_similarity(left: list[float], right: list[float]) -> float:
    if len(left) != len(right):
        raise ValueError("embedding vectors must have consistent dimensions.")
    dot = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return dot / (left_norm * right_norm)


def _int_field(payload: dict[str, Any], field: str) -> int:
    value = payload.get(field)
    if not isinstance(value, int):
        raise TypeError(f"projected `{field}` must be an integer.")
    return value


def _str_field(payload: dict[str, Any], field: str) -> str:
    value = payload.get(field)
    if not isinstance(value, str) or not value:
        raise TypeError(f"projected `{field}` must be a non-empty string.")
    return value


def _scale_field(payload: dict[str, Any], field: str) -> float:
    value = payload.get(field)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"projected `{field}` must be numeric.")
    return _clamp_scale(float(value))


def _clamp_scale(value: float) -> float:
    if not math.isfinite(value):
        raise ValueError("projected numeric values must be finite.")
    return max(-1.0, min(1.0, value))

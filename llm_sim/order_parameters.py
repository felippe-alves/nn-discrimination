"""Order-parameter computation from text questionnaire payloads."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import sha1
from math import sqrt
from typing import Any

from .likert import get_likert_profile, ordinal_to_unit_interval


def compute_r_c_w_only(
    *,
    ideology_responses: list[dict[Any, Any]],
    agent_groups: dict[int, str],
    likert_width: int,
    question_ids: Sequence[str],
) -> float:
    """Compute r_c_w from ideology vectors alone (no trust data needed).

    Used to compute r_c_w at t=0 (pre-run) when only ideology_pre is available.
    """
    agent_ids = sorted(int(a) for a in agent_groups.keys())
    if len(agent_ids) <= 1:
        return 0.0

    stance_labels = [level.label for level in get_likert_profile(likert_width).stance_levels]
    stance_value = {
        label: ordinal_to_unit_interval(index + 1, likert_width)
        for index, label in enumerate(stance_labels)
    }
    question_index = {qid: idx for idx, qid in enumerate(question_ids)}
    agent_index = {aid: idx for idx, aid in enumerate(agent_ids)}
    num_agents = len(agent_ids)
    num_questions = len(question_ids)

    vectors = [[0.0] * num_questions for _ in range(num_agents)]
    for row in ideology_responses:
        aid = int(row["agent_id"])
        qid = str(row["question_id"])
        if aid in agent_index and qid in question_index:
            vectors[agent_index[aid]][question_index[qid]] = float(stance_value[str(row["stance_label"])])

    norms = [sqrt(sum(v * v for v in vec)) for vec in vectors]
    group = [
        [1.0 if agent_groups[agent_ids[i]] == agent_groups[agent_ids[j]] else 0.0 for j in range(num_agents)]
        for i in range(num_agents)
    ]

    r_c_w = 0.0
    for i in range(num_agents):
        for j in range(i + 1, num_agents):
            if norms[i] == 0.0 or norms[j] == 0.0:
                rho = 0.0
            else:
                dot = sum(vectors[i][k] * vectors[j][k] for k in range(num_questions))
                rho = dot / (norms[i] * norms[j])
            r_c_w += group[i][j] * rho

    return r_c_w / (num_agents * (num_agents - 1))


@dataclass(frozen=True)
class PairwiseMetricResult:
    r_w_mu: float
    r_mu_c: float
    r_c_w: float
    artifacts: dict[str, Any]


def compute_pairwise_order_parameters(
    *,
    ideology_responses: list[dict[str, Any]],
    trust_responses: list[dict[str, Any]],
    agent_groups: dict[int, str],
    likert_width: int,
    question_ids: Sequence[str],
) -> PairwiseMetricResult:
    """Compute draft-equivalent order parameters from questionnaire payloads.

    Definitions:
      r_w_mu = (1/(N*(N-1))) * sum_{i<j} rho_ij * (eta_ij + eta_ji)
      r_mu_c = (1/(N*(N-1))) * sum_{i<j} G_ij   * (eta_ij + eta_ji)
      r_c_w  = (1/(N*(N-1))) * sum_{i<j} G_ij   * rho_ij
    where G_ij = 1 if agents i,j are in the same group, else 0.
    """

    agent_ids = sorted(int(agent_id) for agent_id in agent_groups.keys())
    if len(agent_ids) <= 1:
        return PairwiseMetricResult(
            r_w_mu=0.0,
            r_mu_c=0.0,
            r_c_w=0.0,
            artifacts={
                "formula_version": "draft_pairwise_v1",
                "agent_count": len(agent_ids),
                "question_count": len(question_ids),
                "question_ids_sha1": sha1("\n".join(question_ids).encode("utf-8")).hexdigest(),
                "rho_shape": [len(agent_ids), len(agent_ids)],
                "eta_shape": [len(agent_ids), len(agent_ids)],
                "group_shape": [len(agent_ids), len(agent_ids)],
            },
        )

    stance_labels = [level.label for level in get_likert_profile(likert_width).stance_levels]
    trust_labels = [level.label for level in get_likert_profile(likert_width).trust_levels]
    stance_value = {
        label: ordinal_to_unit_interval(index + 1, likert_width) for index, label in enumerate(stance_labels)
    }
    # ordinal_to_unit_interval already returns [-1, +1] via -1 + 2*(k-1)/(L-1),
    # matching the theory's η_{I|J} convention (+1 = fully trusted, -1 = fully distrusted).
    # Do NOT apply a second 2x-1 remap here.
    trust_value = {
        label: ordinal_to_unit_interval(index + 1, likert_width)
        for index, label in enumerate(trust_labels)
    }

    question_index = {question_id: idx for idx, question_id in enumerate(question_ids)}
    agent_index = {agent_id: idx for idx, agent_id in enumerate(agent_ids)}
    num_agents = len(agent_ids)
    num_questions = len(question_ids)

    vectors = [[0.0 for _ in range(num_questions)] for _ in range(num_agents)]
    seen_questions: dict[int, set[str]] = {agent_id: set() for agent_id in agent_ids}
    for row in ideology_responses:
        agent_id = int(row["agent_id"])
        question_id = str(row["question_id"])
        stance_label = str(row["stance_label"])
        if agent_id not in agent_index:
            raise ValueError(f"unexpected ideology agent_id {agent_id}")
        if question_id not in question_index:
            raise ValueError(f"unexpected ideology question_id {question_id!r}")
        if stance_label not in stance_value:
            raise ValueError(f"unexpected ideology stance_label {stance_label!r}")
        if question_id in seen_questions[agent_id]:
            raise ValueError(f"duplicate ideology response for agent {agent_id}, question {question_id}")
        seen_questions[agent_id].add(question_id)
        vectors[agent_index[agent_id]][question_index[question_id]] = float(stance_value[stance_label])

    for agent_id, seen in seen_questions.items():
        if len(seen) != num_questions:
            raise ValueError(
                f"incomplete ideology responses for agent {agent_id}: {len(seen)} of {num_questions} questions"
            )

    eta = [[1.0 if i == j else 0.0 for j in range(num_agents)] for i in range(num_agents)]
    seen_pairs: set[tuple[int, int]] = set()
    for row in trust_responses:
        receptor_id = int(row["agent_id"])
        emitter_id = int(row["target_agent_id"])
        trust_label = str(row["trust_label"])
        if receptor_id not in agent_index:
            raise ValueError(f"unexpected trust agent_id {receptor_id}")
        if emitter_id not in agent_index:
            raise ValueError(f"unexpected trust target_agent_id {emitter_id}")
        if receptor_id == emitter_id:
            raise ValueError("trust response cannot include self target")
        if trust_label not in trust_value:
            raise ValueError(f"unexpected trust_label {trust_label!r}")
        pair = (receptor_id, emitter_id)
        if pair in seen_pairs:
            raise ValueError(f"duplicate trust response pair {pair}")
        seen_pairs.add(pair)
        eta[agent_index[receptor_id]][agent_index[emitter_id]] = float(trust_value[trust_label])

    expected_pairs = {(a, b) for a in agent_ids for b in agent_ids if a != b}
    if seen_pairs != expected_pairs:
        missing = sorted(expected_pairs - seen_pairs)
        raise ValueError(f"incomplete trust response matrix; missing {len(missing)} pairs")

    rho = [[1.0 if i == j else 0.0 for j in range(num_agents)] for i in range(num_agents)]
    norms = [sqrt(sum(value * value for value in vector)) for vector in vectors]
    for i in range(num_agents):
        for j in range(i + 1, num_agents):
            if norms[i] == 0.0 or norms[j] == 0.0:
                rho_value = 0.0
            else:
                dot = sum(vectors[i][k] * vectors[j][k] for k in range(num_questions))
                rho_value = dot / (norms[i] * norms[j])
            rho[i][j] = rho_value
            rho[j][i] = rho_value

    group = [[1.0 if agent_groups[agent_ids[i]] == agent_groups[agent_ids[j]] else 0.0 for j in range(num_agents)] for i in range(num_agents)]

    r_w_mu = 0.0
    r_mu_c = 0.0
    r_c_w = 0.0
    for i in range(num_agents):
        for j in range(i + 1, num_agents):
            eta_sym = eta[i][j] + eta[j][i]
            r_w_mu += rho[i][j] * eta_sym
            r_mu_c += group[i][j] * eta_sym
            r_c_w += group[i][j] * rho[i][j]

    scale = 1.0 / (num_agents * (num_agents - 1))
    return PairwiseMetricResult(
        r_w_mu=r_w_mu * scale,
        r_mu_c=r_mu_c * scale,
        r_c_w=r_c_w * scale,
        artifacts={
            "formula_version": "draft_pairwise_v1",
            "agent_count": num_agents,
            "question_count": num_questions,
            "question_ids_sha1": sha1("\n".join(question_ids).encode("utf-8")).hexdigest(),
            "rho_shape": [num_agents, num_agents],
            "eta_shape": [num_agents, num_agents],
            "group_shape": [num_agents, num_agents],
        },
    )

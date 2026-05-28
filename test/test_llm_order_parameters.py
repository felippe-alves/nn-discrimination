from __future__ import annotations

import math

from llm_sim.order_parameters import compute_pairwise_order_parameters


def test_pairwise_order_parameter_formula_fixture() -> None:
    question_ids = ["q1", "q2"]
    ideology_responses = [
        {"agent_id": 1, "question_id": "q1", "stance_label": "strongly_support"},
        {"agent_id": 1, "question_id": "q2", "stance_label": "mixed"},
        {"agent_id": 2, "question_id": "q1", "stance_label": "support"},
        {"agent_id": 2, "question_id": "q2", "stance_label": "somewhat_support"},
        {"agent_id": 3, "question_id": "q1", "stance_label": "strongly_oppose"},
        {"agent_id": 3, "question_id": "q2", "stance_label": "mixed"},
    ]
    trust_responses = [
        {"agent_id": 1, "target_agent_id": 2, "trust_label": "trust"},
        {"agent_id": 1, "target_agent_id": 3, "trust_label": "somewhat_distrust"},
        {"agent_id": 2, "target_agent_id": 1, "trust_label": "somewhat_trust"},
        {"agent_id": 2, "target_agent_id": 3, "trust_label": "uncertain"},
        {"agent_id": 3, "target_agent_id": 1, "trust_label": "distrust"},
        {"agent_id": 3, "target_agent_id": 2, "trust_label": "somewhat_trust"},
    ]
    groups = {1: "A", 2: "A", 3: "B"}
    metrics = compute_pairwise_order_parameters(
        ideology_responses=ideology_responses,
        trust_responses=trust_responses,
        agent_groups=groups,
        likert_width=7,
        question_ids=question_ids,
    )

    assert math.isfinite(metrics.r_w_mu)
    assert math.isfinite(metrics.r_mu_c)
    assert math.isfinite(metrics.r_c_w)
    assert metrics.artifacts["formula_version"] == "draft_pairwise_v1"
    assert metrics.artifacts["question_count"] == 2
    assert metrics.artifacts["agent_count"] == 3


def test_questionnaire_to_rho_extremes_and_zero_vector_guard() -> None:
    question_ids = ["q1", "q2", "q3"]
    ideology_responses = [
        {"agent_id": 1, "question_id": "q1", "stance_label": "strongly_support"},
        {"agent_id": 1, "question_id": "q2", "stance_label": "strongly_support"},
        {"agent_id": 1, "question_id": "q3", "stance_label": "strongly_support"},
        {"agent_id": 2, "question_id": "q1", "stance_label": "strongly_support"},
        {"agent_id": 2, "question_id": "q2", "stance_label": "strongly_support"},
        {"agent_id": 2, "question_id": "q3", "stance_label": "strongly_support"},
        {"agent_id": 3, "question_id": "q1", "stance_label": "mixed"},
        {"agent_id": 3, "question_id": "q2", "stance_label": "mixed"},
        {"agent_id": 3, "question_id": "q3", "stance_label": "mixed"},
    ]
    trust_responses = [
        {"agent_id": 1, "target_agent_id": 2, "trust_label": "uncertain"},
        {"agent_id": 1, "target_agent_id": 3, "trust_label": "uncertain"},
        {"agent_id": 2, "target_agent_id": 1, "trust_label": "uncertain"},
        {"agent_id": 2, "target_agent_id": 3, "trust_label": "uncertain"},
        {"agent_id": 3, "target_agent_id": 1, "trust_label": "uncertain"},
        {"agent_id": 3, "target_agent_id": 2, "trust_label": "uncertain"},
    ]
    groups = {1: "A", 2: "A", 3: "B"}
    metrics = compute_pairwise_order_parameters(
        ideology_responses=ideology_responses,
        trust_responses=trust_responses,
        agent_groups=groups,
        likert_width=7,
        question_ids=question_ids,
    )

    assert metrics.r_w_mu == 0.0
    assert metrics.r_mu_c == 0.0
    assert math.isclose(metrics.r_c_w, 1.0 / 6.0, rel_tol=1e-9, abs_tol=1e-12)

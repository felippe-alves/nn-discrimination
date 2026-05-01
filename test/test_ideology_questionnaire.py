from __future__ import annotations

from pathlib import Path

from llm_sim.ideology_questionnaire import (
    aggregate_ideology_scores,
    load_ideology_question_bank,
    validate_ideology_responses,
)


def test_ideology_bank_integrity() -> None:
    root = Path(__file__).resolve().parents[1]
    bank = load_ideology_question_bank(
        str(root / "data" / "ideology_questionnaire_realistic_v1_60.json"),
        expected_version="ideology-realistic-v1-60",
    )
    assert len(bank.questions) == 60
    assert len({q.question_id for q in bank.questions}) == 60
    assert all(q.question_text.strip() for q in bank.questions)
    assert all(q.concept_cluster.strip() for q in bank.questions)


def test_ideology_response_validation_and_scoring() -> None:
    root = Path(__file__).resolve().parents[1]
    bank = load_ideology_question_bank(str(root / "data" / "ideology_questionnaire_realistic_v1_60.json"))
    responses = []
    for aid in (1, 2):
        for q in bank.questions:
            responses.append(
                {
                    "agent_id": aid,
                    "question_id": q.question_id,
                    "stance_label": "support",
                    "confidence_label": "medium",
                    "rationale_tag": "values",
                }
            )
    validate_ideology_responses(responses, question_bank=bank, likert_width=7, agent_ids=[1, 2])
    score = aggregate_ideology_scores(responses, 7)
    assert score["ideology_mean"] > 0

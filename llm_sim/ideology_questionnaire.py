"""Fixed ideological questionnaire loading, validation, and scoring."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .likert import get_likert_profile, ordinal_to_unit_interval


@dataclass(frozen=True)
class IdeologyQuestion:
    question_id: str
    question_text: str
    concept_cluster: str
    source_issue_ids: tuple[str, ...]


@dataclass(frozen=True)
class IdeologyQuestionBank:
    version: str
    questions: tuple[IdeologyQuestion, ...]


def load_ideology_question_bank(path: str, *, expected_version: str | None = None) -> IdeologyQuestionBank:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    version = str(payload.get("version", ""))
    if expected_version is not None and version != expected_version:
        raise ValueError(f"ideology questionnaire version {version!r} did not match {expected_version!r}")
    questions = tuple(
        IdeologyQuestion(
            question_id=str(q["question_id"]),
            question_text=str(q["question_text"]),
            concept_cluster=str(q["concept_cluster"]),
            source_issue_ids=tuple(str(x) for x in q.get("source_issue_ids", [])),
        )
        for q in payload.get("questions", [])
    )
    if len(questions) != 60:
        raise ValueError(f"ideology questionnaire must contain exactly 60 questions, found {len(questions)}")
    ids = [q.question_id for q in questions]
    if len(set(ids)) != len(ids):
        raise ValueError("ideology questionnaire contains duplicate question_id values")
    for q in questions:
        if not q.question_text.strip():
            raise ValueError(f"empty question_text for {q.question_id}")
        if not q.concept_cluster.strip():
            raise ValueError(f"empty concept_cluster for {q.question_id}")
    return IdeologyQuestionBank(version=version, questions=questions)


def ideology_response_schema(likert_width: int) -> dict[str, Any]:
    labels = [level.label for level in get_likert_profile(likert_width).stance_levels]
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["responses"],
        "properties": {
            "responses": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["agent_id", "question_id", "stance_label", "confidence_label", "rationale_tag"],
                    "properties": {
                        "agent_id": {"type": "integer", "minimum": 1},
                        "question_id": {"type": "string", "minLength": 1},
                        "stance_label": {"type": "string", "enum": labels},
                        "confidence_label": {"type": "string", "enum": ["low", "medium", "high"]},
                        "rationale_tag": {"type": "string", "enum": ["values", "evidence", "identity", "reciprocity", "uncertain"]},
                    },
                },
            }
        },
    }


def validate_ideology_responses(
    responses: list[dict[str, Any]],
    *,
    question_bank: IdeologyQuestionBank,
    likert_width: int,
    agent_ids: list[int],
) -> None:
    allowed_labels = {l.label for l in get_likert_profile(likert_width).stance_levels}
    qids = {q.question_id for q in question_bank.questions}
    per_agent_seen: dict[int, set[str]] = {a: set() for a in agent_ids}
    for row in responses:
        a = int(row["agent_id"])
        qid = str(row["question_id"])
        label = str(row["stance_label"])
        if a not in per_agent_seen:
            raise ValueError(f"unexpected agent_id {a}")
        if qid not in qids:
            raise ValueError(f"unexpected question_id {qid!r}")
        if label not in allowed_labels:
            raise ValueError(f"invalid stance_label {label!r}")
        if qid in per_agent_seen[a]:
            raise ValueError(f"duplicate response for agent {a}, question {qid}")
        per_agent_seen[a].add(qid)
    expected = len(qids)
    for a, seen in per_agent_seen.items():
        if len(seen) != expected:
            raise ValueError(f"agent {a} has {len(seen)} ideology responses, expected {expected}")


def aggregate_ideology_scores(responses: list[dict[str, Any]], likert_width: int) -> dict[str, float]:
    labels = [l.label for l in get_likert_profile(likert_width).stance_levels]
    label_to_ord = {label: i + 1 for i, label in enumerate(labels)}
    vals = [ordinal_to_unit_interval(label_to_ord[str(r["stance_label"])], likert_width) for r in responses]
    return {"ideology_mean": (sum(vals) / len(vals)) if vals else 0.0}

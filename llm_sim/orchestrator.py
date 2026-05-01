"""Text-first questionnaire-driven execution orchestrator (v2)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import random
import json
from pathlib import Path

from .db import (
    LLMSimDatabase,
    initialize_manifest_runs,
    insert_interaction,
    pending_runs,
    set_experiment_status,
    set_run_status,
    store_final_state,
    store_metrics,
    store_questionnaire,
)
from .issues import JsonIssueLoader
from .likert import get_likert_profile
from .manifest import LLMSimManifest
from .text_questionnaires import aggregate_trust_scores
from .text_questionnaires import trust_questionnaire_schema
from .text_prompts import render_agent_prompt_template, render_fixed_ideology_questionnaire_prompt
from .ideology_questionnaire import (
    IdeologyQuestionBank,
    aggregate_ideology_scores,
    ideology_response_schema,
    load_ideology_question_bank,
    validate_ideology_responses,
)


@dataclass(frozen=True)
class ExecutionReport:
    experiment_id: int
    planned_runs: int
    completed_runs: int
    skipped_runs: int
    failed_runs: int
    db_path: str


def execute_manifest(manifest: LLMSimManifest, *, resume: bool = False) -> ExecutionReport:
    db = LLMSimDatabase(manifest.experiment.sqlite_path)
    experiment_id = initialize_manifest_runs(db, manifest, status="running")
    rows = pending_runs(db, experiment_id)
    completed = 0
    failed = 0
    skipped = 0
    bank = JsonIssueLoader().load(manifest.issues.bank_path, expected_version=manifest.issues.bank_version)
    ideology_bank = load_ideology_question_bank(
        manifest.ideology_questionnaire.bank_path,
        expected_version=manifest.ideology_questionnaire.bank_version,
    )

    for row in rows:
        run_id = int(row["id"])
        try:
            _run_one(
                db,
                manifest,
                run_id,
                int(row["seed"]),
                bank.issue_ids[: int(row["num_issues"])],
                float(row["fd_value"]),
                ideology_bank,
            )
            completed += 1
        except Exception as exc:
            set_run_status(db, run_id, "failed", error_text=str(exc))
            failed += 1

    set_experiment_status(db, experiment_id, "failed" if failed else "completed")
    return ExecutionReport(
        experiment_id=experiment_id,
        planned_runs=len(rows),
        completed_runs=completed,
        skipped_runs=skipped,
        failed_runs=failed,
        db_path=manifest.experiment.sqlite_path,
    )


def finalize_manifest(manifest: LLMSimManifest) -> ExecutionReport:
    db = LLMSimDatabase(manifest.experiment.sqlite_path)
    experiment_id = initialize_manifest_runs(db, manifest, status="completed")
    return ExecutionReport(experiment_id, 0, 0, 0, 0, manifest.experiment.sqlite_path)


def _run_one(
    db: LLMSimDatabase,
    manifest: LLMSimManifest,
    run_id: int,
    seed: int,
    issue_ids: tuple[str, ...],
    fd_value: float,
    ideology_bank: IdeologyQuestionBank,
) -> None:
    set_run_status(db, run_id, "running")
    rng = random.Random(seed)
    n = manifest.population.num_agents
    n_a = manifest.population.num_agents_A
    profile = get_likert_profile(manifest.issues.likert_profile)
    stance_labels = [l.label for l in profile.stance_levels]
    trust_labels = [l.label for l in profile.trust_levels]
    d_label_to_ordinal = {level.label: level.ordinal for level in profile.d_levels}
    salience_ordinal = d_label_to_ordinal[manifest.discrimination.group_salience_label]
    # Map Likert ordinal to [0, 1] probability band for discrimination-trigger intensity.
    if len(profile.d_levels) == 1:
        salience_ratio = 0.5
    else:
        salience_ratio = (salience_ordinal - 1) / (len(profile.d_levels) - 1)
    discrimination_trigger_prob = 0.10 + 0.55 * salience_ratio
    groups: dict[int, str] = {agent_id: ("A" if agent_id <= n_a else "B") for agent_id in range(1, n + 1)}
    num_discriminators = int(round(fd_value * max(1, n_a)))
    discriminator_ids = set(range(1, min(n_a, num_discriminators) + 1))

    issue_state: dict[tuple[int, str], str] = {}
    trust_state: dict[tuple[int, int], str] = {}
    for a in range(1, n + 1):
        for issue in issue_ids:
            issue_state[(a, issue)] = rng.choice(stance_labels)
        for b in range(1, n + 1):
            if a == b:
                continue
            trust_state[(a, b)] = rng.choice(trust_labels)

    names = _load_dataset_entries(manifest.names_dataset_path, "entries")
    personas = _load_dataset_entries(manifest.persona_dataset_path, "entries")
    agent_profiles: dict[int, dict[str, Any]] = {}
    for agent_id in range(1, n + 1):
        name_row = names[(agent_id - 1) % len(names)]
        persona_row = personas[(agent_id - 1) % len(personas)]
        group = groups[agent_id]
        agent_profiles[agent_id] = {
            "identity": {"agent_id": agent_id, "name": name_row["name"], "group": group},
            "social_context": {
                "community": "abstract_local_forum",
                "role": "participant",
                "discriminator": agent_id in discriminator_ids,
            },
            "persona": persona_row,
            "issue_stances": [],
            "trust_map": [],
            "interaction_history": [],
        }

    if manifest.ideology_questionnaire.mode == "pre_post":
        ideology_pre = _build_ideology_payload(
            agent_profiles=agent_profiles,
            issue_state=issue_state,
            issue_ids=issue_ids,
            question_bank=ideology_bank,
            likert_width=manifest.issues.likert_profile,
            scope="ideology_pre",
        )
        store_questionnaire(db, run_id, "ideology_pre", ideology_pre)

    i = 0
    for _step in range(manifest.population.interaction_steps):
        for receptor in range(1, n + 1):
            emitters = [x for x in range(1, n + 1) if x != receptor]
            emitter = rng.choice(emitters)
            issue = rng.choice(issue_ids)
            i += 1
            # text-only update rule: receptor probabilistically shifts toward emitter stance
            emitter_stance = issue_state[(emitter, issue)]
            current = issue_state[(receptor, issue)]
            if rng.random() < 0.55:
                issue_state[(receptor, issue)] = emitter_stance
            # trust update
            receptor_group = groups[receptor]
            emitter_group = groups[emitter]
            is_out_group = receptor_group != emitter_group
            receptor_discriminator = receptor in discriminator_ids
            if current == emitter_stance and rng.random() < 0.6:
                trust_state[(receptor, emitter)] = trust_labels[min(len(trust_labels) - 1, trust_labels.index(trust_state[(receptor, emitter)]) + 1)]
            elif rng.random() < 0.35:
                trust_state[(receptor, emitter)] = trust_labels[max(0, trust_labels.index(trust_state[(receptor, emitter)]) - 1)]
            # Discrimination trigger: discriminator receptors downgrade trust for out-group emitters more often.
            if receptor_discriminator and is_out_group and rng.random() < discrimination_trigger_prob:
                trust_state[(receptor, emitter)] = trust_labels[
                    max(0, trust_labels.index(trust_state[(receptor, emitter)]) - 1)
                ]
            insert_interaction(db, run_id, i, receptor, emitter, issue, f"Discussed {issue}")
            agent_profiles[receptor]["interaction_history"].append(
                {
                    "with_agent_id": emitter,
                    "with_agent_group": emitter_group,
                    "issue_id": issue,
                    "summary": f"Discussed {issue} with agent from group {emitter_group}",
                }
            )
        if manifest.ideology_questionnaire.mode == "per_macro_step":
            step_payload = _build_ideology_payload(
                agent_profiles=agent_profiles,
                issue_state=issue_state,
                issue_ids=issue_ids,
                question_bank=ideology_bank,
                likert_width=manifest.issues.likert_profile,
                scope=f"ideology_step_{_step + 1}",
            )
            store_questionnaire(db, run_id, f"ideology_step_{_step + 1}", step_payload)

    issue_rows = [(a, issue, label) for (a, issue), label in issue_state.items()]
    trust_rows = [(r, e, label) for (r, e), label in trust_state.items()]
    store_final_state(db, run_id, issue_rows, trust_rows)

    ideology_post = _build_ideology_payload(
        agent_profiles=agent_profiles,
        issue_state=issue_state,
        issue_ids=issue_ids,
        question_bank=ideology_bank,
        likert_width=manifest.issues.likert_profile,
        scope="ideology_post",
    )
    if manifest.ideology_questionnaire.mode in {"post_run", "pre_post"}:
        store_questionnaire(db, run_id, "ideology_post", ideology_post)
    trust_q = {
        "responses": [
            {"agent_id": r, "target_agent_id": e, "trust_label": label, "rationale_tag": "consistency"}
            for (r, e), label in trust_state.items()
        ],
        "agent_prompts": {},
    }
    for agent_id in range(1, n + 1):
        issue_state_rows = [{"issue_id": issue, "stance_label": issue_state[(agent_id, issue)], "confidence_label": "medium"} for issue in issue_ids]
        trust_rows_agent = [
            {
                "target_agent_id": other,
                "target_group": groups[other],
                "trust_label": trust_state[(agent_id, other)],
            }
            for other in range(1, n + 1)
            if other != agent_id
        ]
        agent_profiles[agent_id]["issue_stances"] = issue_state_rows
        agent_profiles[agent_id]["trust_map"] = trust_rows_agent
        trust_q["agent_prompts"][str(agent_id)] = render_agent_prompt_template(
            agent_profile=agent_profiles[agent_id],
            task="Complete trust ratings for all listed target agents.",
            output_schema=trust_questionnaire_schema(manifest.issues.likert_profile),
        )
    store_questionnaire(db, run_id, "trust", trust_q)

    ideology_scores = aggregate_ideology_scores(ideology_post["responses"], manifest.issues.likert_profile)
    trust_scores = aggregate_trust_scores(trust_q["responses"], manifest.issues.likert_profile)
    r_w_mu = float(trust_scores["trust_mean"])
    r_mu_c = float(ideology_scores["ideology_mean"])
    r_c_w = (r_w_mu + r_mu_c) / 2.0
    store_metrics(db, run_id, r_w_mu, r_mu_c, r_c_w, "text_questionnaire_v2")
    set_run_status(db, run_id, "completed")


def _load_dataset_entries(path: str, key: str) -> list[dict[str, Any]]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = payload.get(key, [])
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"dataset {path!r} must define non-empty list field {key!r}")
    return [dict(row) for row in rows]


def _build_ideology_payload(
    *,
    agent_profiles: dict[int, dict[str, Any]],
    issue_state: dict[tuple[int, str], str],
    issue_ids: tuple[str, ...],
    question_bank: IdeologyQuestionBank,
    likert_width: int,
    scope: str,
) -> dict[str, Any]:
    responses: list[dict[str, Any]] = []
    prompts: dict[str, str] = {}
    schema = ideology_response_schema(likert_width)
    for agent_id, profile in agent_profiles.items():
        for question in question_bank.questions:
            source_issue = next((sid for sid in question.source_issue_ids if sid in issue_ids), issue_ids[0])
            responses.append(
                {
                    "agent_id": agent_id,
                    "question_id": question.question_id,
                    "stance_label": issue_state[(agent_id, source_issue)],
                    "confidence_label": "medium",
                    "rationale_tag": "values",
                }
            )
        prompts[str(agent_id)] = render_fixed_ideology_questionnaire_prompt(
            agent_profile=profile,
            questions=[
                {
                    "question_id": q.question_id,
                    "question_text": q.question_text,
                    "concept_cluster": q.concept_cluster,
                }
                for q in question_bank.questions
            ],
            output_schema=schema,
        )
    validate_ideology_responses(
        responses,
        question_bank=question_bank,
        likert_width=likert_width,
        agent_ids=sorted(agent_profiles.keys()),
    )
    return {
        "scope": scope,
        "questionnaire_version": question_bank.version,
        "question_count": len(question_bank.questions),
        "responses": responses,
        "agent_prompts": prompts,
    }
